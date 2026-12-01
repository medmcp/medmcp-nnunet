r"""``medmcp-nnunet-job``: the standalone background-job entrypoint.

Training, large prediction batches and planning/preprocessing run here, never in
the MCP server. The job needs nothing from the
server: it takes its parameters on the command line, writes its state, log and
nnU-Net's results to files under the workspace, and can therefore be launched by
anything that runs the stack image with the workspace mounted --

- a MedMCP core that runs stack jobs starts it in a container of its own, from
  the approved tool call: ``medmcp-nnunet-job call start_training '<arguments>'``
  (the image's ``org.medmcp.stack`` label names ``medmcp-nnunet-job call`` as its
  job runner). ``call`` validates the arguments exactly as the tool does and then
  runs ``train``;
- without such a core, ``start_training`` spawns ``train`` as a detached process
  inside the stack container (so it ends when the core removes that container:
  idle, or restart);
- by hand: ``docker run -d ... <image> medmcp-nnunet-job train --dataset 4 ...``.

Usage::

    medmcp-nnunet-job call start_training|resume_training|start_prediction|plan_and_preprocess \
        '<JSON arguments>'

    medmcp-nnunet-job train --dataset 4 --configuration 3d_fullres --fold 0 \
        [--trainer nnUNetTrainer] [--plans nnUNetPlans] [--continue] \
        [--device auto] [--checkpoint-every 5] [--num-workers N] \
        [--pretrained-weights PATH] [--nnunet-dir DIR]

The job's files are in ``<nnunet_dir>/jobs/<job_id>/`` (see
:mod:`medmcp_nnunet.tools._jobs`). Exit code 0 = done, 1 = failed, 143 = stopped.
"""

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from medmcp_nnunet.tools import _jobs
from medmcp_nnunet.tools._paths import find_dataset_name, resolve_dirs
from medmcp_nnunet.tools._proc import with_ext_trainers

JsonDict = dict[str, Any]

EXIT_STOPPED = 143
# Set by a MedMCP core that runs stack jobs: a JSON file it shows in its jobs
# list, {"fraction": 0..1, "text": "..."}.
CORE_PROGRESS_ENV = "MEDMCP_JOB_PROGRESS"


def _fmt_minutes(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def core_progress(state: JsonDict) -> JsonDict | None:
    """Progress as the core's jobs list shows it: epochs for a training, cases otherwise."""
    kind = state.get("kind", "train")
    if kind == "predict":
        return _predict_progress(state)
    if kind == "preprocess":
        return _preprocess_progress(state)
    folder = state.get("output_folder")
    num_epochs = state.get("num_epochs")
    if not folder:
        return None
    progress = _jobs.parse_progress(Path(str(folder)))
    done = int(progress.get("epochs_completed") or 0)
    parts: list[str] = []
    fraction: float | None = None
    if isinstance(num_epochs, int) and num_epochs > 0:
        parts.append(f"epoch {done}/{num_epochs}")
        fraction = min(1.0, done / num_epochs)
        mean = progress.get("mean_epoch_time_sec")
        if isinstance(mean, int | float) and done < num_epochs:
            parts.append(f"~{_fmt_minutes((num_epochs - done) * float(mean))} left")
    else:
        parts.append(f"epoch {done}")
    best = progress.get("best_ema_pseudo_dice")
    if isinstance(best, int | float):
        parts.insert(1, f"pseudo-Dice {best:.2f}")
    out: JsonDict = {"text": " · ".join(parts)}
    if fraction is not None:
        out["fraction"] = round(fraction, 4)
    return out


def _predict_progress(state: JsonDict) -> JsonDict | None:
    progress: JsonDict = dict(state.get("progress") or {})
    total = progress.get("total")
    if not isinstance(total, int) or total <= 0:
        return {"text": str(state.get("phase") or "starting")}
    done = int(progress.get("done") or 0)
    parts = [f"case {done}/{total}"]
    if progress.get("failed"):
        parts.append(f"{progress['failed']} failed")
    mean = progress.get("case_sec_mean")
    to_go = total - done
    if isinstance(mean, int | float) and to_go > 0:
        parts.append(f"~{_fmt_minutes(to_go * float(mean))} left")
    return {"fraction": round(min(1.0, done / total), 4), "text": " · ".join(parts)}


def _preprocess_progress(state: JsonDict) -> JsonDict | None:
    from medmcp_nnunet.tools.dataset import preprocess_progress

    progress = preprocess_progress(state)
    out: JsonDict = {"text": str(progress.get("text") or "planning")}
    if isinstance(progress.get("fraction"), float):
        out["fraction"] = progress["fraction"]
    return out


def _write_core_progress(state: JsonDict) -> None:
    """Best effort: a job without a core, or a progress file it cannot write, still trains."""
    target = os.environ.get(CORE_PROGRESS_ENV, "").strip()
    if not target:
        return
    with contextlib.suppress(Exception):
        progress = core_progress(state)
        if progress is None:
            return
        tmp = Path(target).with_suffix(".tmp")
        tmp.write_text(json.dumps(progress), encoding="utf-8")
        os.replace(tmp, target)


class _Job:
    """Owns one job's state file, heartbeat and stop handling."""

    def __init__(self, jdir: Path, state: JsonDict) -> None:
        self.jdir = jdir
        self.state = state
        self.lock = threading.Lock()
        self.finished = threading.Event()

    def update(self, changes: JsonDict) -> None:
        with self.lock:
            self.state.update(changes)
            self.state["heartbeat_at"] = time.time()
            _jobs.write_state(self.jdir, self.state)

    def finish(self, status: str, exit_code: int, **extra: Any) -> None:
        self.finished.set()
        self.update({"status": status, "exit_code": exit_code, "finished_at": time.time(), **extra})

    def heartbeat_loop(self) -> None:
        """Refresh the heartbeat; turn a stop request into SIGTERM to our group."""
        while not self.finished.wait(_jobs.HEARTBEAT_SEC):
            if (self.jdir / _jobs.STOP_FILE).exists():
                print("[medmcp-nnunet] stop requested; terminating", flush=True)
                self.stop()
                return
            with contextlib.suppress(OSError):
                self.update({})
            _write_core_progress(self.state)

    def stop(self) -> None:
        """Record 'stopped' and terminate this process and its worker processes."""
        if not self.finished.is_set():
            with contextlib.suppress(OSError):
                self.finish("stopped", EXIT_STOPPED)
        sys.stdout.flush()
        sys.stderr.flush()
        # Our DA workers share our process group (we made ourselves its leader).
        with contextlib.suppress(OSError):
            os.killpg(os.getpgid(0), signal.SIGKILL)
        os._exit(EXIT_STOPPED)


def _redirect_output(log_path: Path) -> None:
    """Send this process's stdout/stderr (fd 1 and 2) to the job log, appending."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="medmcp-nnunet-job", description="medmcp-nnunet background jobs"
    )
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train (or continue training) one nnU-Net fold")
    t.add_argument("--dataset", required=True, help="dataset id or DatasetXXX_Name")
    t.add_argument("--configuration", required=True, help="e.g. 2d, 3d_fullres")
    t.add_argument("--fold", required=True, help="0-4 or 'all'")
    t.add_argument("--trainer", default="nnUNetTrainer")
    t.add_argument("--plans", default="nnUNetPlans")
    t.add_argument("--continue", dest="continue_training", action="store_true")
    t.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    t.add_argument("--checkpoint-every", type=int, default=5)
    t.add_argument("--num-workers", type=int, default=None)
    t.add_argument("--pretrained-weights", default=None)
    t.add_argument("--num-epochs", type=int, default=None, help="override the trainer's")
    t.add_argument("--smauglab-config", default=None, help="SmaugLab JSON config to train with")
    t.add_argument("--npz", action="store_true", help="also save validation softmax")
    t.add_argument("--nnunet-dir", default=None, help="root holding raw/preprocessed/results")
    c = sub.add_parser("call", help="run an approved job tool call (see JOB_TOOLS) as a job")
    c.add_argument("tool", choices=sorted(JOB_TOOLS))
    c.add_argument("arguments", help="the tool call's arguments, as one JSON object")
    return p


# The tools whose calls a core may run as a job (as the image label declares).
JOB_TOOLS = frozenset(
    {"start_training", "resume_training", "start_prediction", "plan_and_preprocess"}
)


def call(tool: str, arguments: str) -> int:
    """Run the ``call`` subcommand: a tool call's arguments, validated, then ``train``.

    The arguments are the ones the person approved for the tool, so they go
    through the same checks (and the same type coercion FastMCP applies) as in
    the tool; a call the tool would refuse fails here with the same message.
    """
    from pydantic import ValidationError, validate_call

    from medmcp_nnunet.tools import training

    try:
        parsed: object = json.loads(arguments)
    except json.JSONDecodeError as exc:
        print(f"arguments are not JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(parsed, dict):
        print("arguments must be a JSON object", file=sys.stderr)
        return 2
    kwargs: JsonDict = parsed  # pyright: ignore[reportUnknownVariableType]
    if tool in {"start_prediction", "plan_and_preprocess"}:
        return _call_work(tool, kwargs)
    prepare = training.prepare_start if tool == "start_training" else training.prepare_resume
    try:
        dirs, request = validate_call(prepare)(**kwargs)
    except (ValidationError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"{tool} refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    argv = training.job_argv(dirs, request, continue_training=tool == "resume_training")
    return train(_parser().parse_args(argv))


def _call_work(tool: str, kwargs: JsonDict) -> int:
    """Validate a start_prediction / plan_and_preprocess call again, then run it here."""
    from pydantic import ValidationError, validate_call

    from medmcp_nnunet.tools import dataset, inference

    try:
        if tool == "start_prediction":
            job = validate_call(inference.prepare_start_prediction)(**kwargs)
        else:
            job = validate_call(dataset.prepare_plan)(**kwargs)
    except (ValidationError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"{tool} refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return run_work(job)


def run_work(job: JsonDict) -> int:
    """Run a prediction batch or a planning/preprocessing job; its exit code.

    ``job``: ``kind`` ("predict" / "preprocess"), ``job_id``, ``dirs`` and the
    ``request`` its runner takes. Shares the training job's state file, heartbeat,
    stop request and log (see :mod:`medmcp_nnunet.tools._jobs`).
    """
    dirs = job["dirs"]
    dirs.ensure()
    kind = str(job["kind"])
    job_id = str(job["job_id"])
    request: JsonDict = dict(job["request"])
    jdir = _jobs.job_dir(dirs, job_id)
    previous = _jobs.read_state(jdir)
    if (
        previous is not None
        and previous.get("pid") != os.getpid()
        and _jobs.effective_status(previous) in _jobs.ACTIVE
    ):
        print(f"job {job_id} is already running (pid {previous.get('pid')})", file=sys.stderr)
        return 2
    log_path = jdir / _jobs.LOG_FILE
    print(f"[medmcp-nnunet] job {job_id}: logging to {log_path}", flush=True)
    _redirect_output(log_path)
    with contextlib.suppress(OSError):
        os.setpgid(0, 0)  # lead our own group so stop takes nnU-Net's workers with us
    _jobs.clear_stop(jdir)
    attempts = list(previous.get("attempts", [])) if previous else []
    now = time.time()
    attempts.append({"started_at": now})
    state: JsonDict = {
        "job_id": job_id,
        "kind": kind,
        "status": "starting",
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_at": now,
        "finished_at": None,
        "exit_code": None,
        "error": None,
        "result": None,
        "nnunet_dir": str(dirs.root),
        "core_job_id": os.environ.get("MEDMCP_JOB_ID") or None,
        "log": str(log_path),
        "request": request,
        "attempts": attempts,
        **dict(job.get("state") or {}),
    }
    runner = _Job(jdir, state)
    runner.update({})
    print(
        f"[medmcp-nnunet] {time.strftime('%Y-%m-%d %H:%M:%S')} {kind} job {job_id} starting "
        f"(pid {os.getpid()}, host {socket.gethostname()})",
        flush=True,
    )

    def _on_sigterm(signum: int, frame: object) -> None:
        runner.stop()

    signal.signal(signal.SIGTERM, _on_sigterm)
    threading.Thread(target=runner.heartbeat_loop, name="heartbeat", daemon=True).start()
    os.environ.update(dirs.env())
    with_ext_trainers(os.environ)
    os.environ.setdefault("nnUNet_compile", "f")
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        if kind == "predict":
            from medmcp_nnunet.tools import _run_predict

            result = _run_predict.run_batch(request, runner.update)  # pyright: ignore[reportUnknownMemberType]
        else:
            from medmcp_nnunet.tools.dataset import run_plan

            result = run_plan(dirs, request, runner.update)
    except BaseException as exc:
        traceback.print_exc()
        sys.stdout.flush()
        runner.finish("failed", 1, error=f"{type(exc).__name__}: {exc}")
        return 1
    runner.finish("done", 0, result=result)
    print(f"[medmcp-nnunet] {time.strftime('%Y-%m-%d %H:%M:%S')} job {job_id} done", flush=True)
    return 0


def _job_copy(jdir: Path, config: str | None) -> str | None:
    """Keep the SmaugLab config with the job, so a resume trains with the same one."""
    if not config:
        return None
    copy = jdir / "smauglab_config.json"
    if Path(config).resolve() != copy.resolve():
        jdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(config, copy)
    return str(copy)


def train(args: argparse.Namespace) -> int:
    """Run the ``train`` subcommand. Returns the process exit code."""
    dirs = resolve_dirs(Path(args.nnunet_dir) if args.nnunet_dir else None)
    dirs.ensure()
    dataset_name = find_dataset_name(dirs, args.dataset)
    fold = str(args.fold)
    job_id = _jobs.job_id_for(dataset_name, args.configuration, fold, args.trainer, args.plans)
    jdir = _jobs.job_dir(dirs, job_id)

    previous = _jobs.read_state(jdir)
    if (
        previous is not None
        and previous.get("pid") != os.getpid()
        and _jobs.effective_status(previous) in _jobs.ACTIVE
    ):
        print(f"job {job_id} is already running (pid {previous.get('pid')})", file=sys.stderr)
        return 2

    log_path = jdir / _jobs.LOG_FILE
    print(f"[medmcp-nnunet] job {job_id}: logging to {log_path}", flush=True)
    _redirect_output(log_path)
    with contextlib.suppress(OSError):
        os.setpgid(0, 0)  # lead our own group so stop can take the DA workers with us
    _jobs.clear_stop(jdir)

    attempts = list(previous.get("attempts", [])) if previous else []
    request: JsonDict = {
        "dataset_name": dataset_name,
        "configuration": args.configuration,
        "fold": fold,
        "trainer": args.trainer,
        "plans": args.plans,
        "device": args.device,
        "continue_training": bool(args.continue_training),
        "checkpoint_every": args.checkpoint_every,
        "num_workers": args.num_workers,
        "pretrained_weights": args.pretrained_weights,
        "npz": bool(args.npz),
        "num_epochs": args.num_epochs,
        "smauglab_config": _job_copy(jdir, args.smauglab_config),
    }
    now = time.time()
    attempts.append({"started_at": now, "continue_training": request["continue_training"]})
    state: JsonDict = {
        "job_id": job_id,
        "kind": "train",
        "status": "starting",
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_at": now,
        "finished_at": None,
        "exit_code": None,
        "error": None,
        "nnunet_dir": str(dirs.root),
        # Set when a MedMCP core runs this as a job container of its own.
        "core_job_id": os.environ.get("MEDMCP_JOB_ID") or None,
        "log": str(log_path),
        "request": request,
        "attempts": attempts,
    }
    job = _Job(jdir, state)
    job.update({})
    print(
        f"[medmcp-nnunet] {time.strftime('%Y-%m-%d %H:%M:%S')} job {job_id} starting "
        f"(pid {os.getpid()}, host {socket.gethostname()}, continue={args.continue_training})",
        flush=True,
    )

    def _on_sigterm(signum: int, frame: object) -> None:
        job.stop()

    signal.signal(signal.SIGTERM, _on_sigterm)
    threading.Thread(target=job.heartbeat_loop, name="heartbeat", daemon=True).start()

    # nnU-Net reads its folders from the environment, and its own __main__ pins the
    # BLAS pools to one thread (the DA workers provide the parallelism).
    os.environ.update(dirs.env())
    with_ext_trainers(os.environ)
    if request["smauglab_config"]:
        os.environ["SMAUGLAB_PARAMS_JSON"] = request["smauglab_config"]
    os.environ.setdefault("nnUNet_compile", "f")
    os.environ.setdefault("MPLBACKEND", "Agg")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    try:
        from medmcp_nnunet.tools import _run_train

        result = _run_train.run(request, job.update)
    except BaseException as exc:
        traceback.print_exc()
        sys.stdout.flush()
        error = f"{type(exc).__name__}: {exc}"
        shm = job.state.get("shm_bytes")
        if (
            (job.state.get("num_workers") or 0) > 0
            and job.state.get("batch_transport") == "shm"
            and isinstance(shm, int)
            and shm < 2**30
            and "worker" in error.lower()
        ):
            error += (
                f" -- the augmentation workers may have run out of /dev/shm ({shm >> 20} MiB);"
                " resume with num_workers=0, or give the container a larger --shm-size."
            )
        job.finish("failed", 1, error=error)
        return 1
    job.finish("done", 0, **result)
    print(f"[medmcp-nnunet] {time.strftime('%Y-%m-%d %H:%M:%S')} job {job_id} done", flush=True)
    return 0


def main(argv: list[str] | None = None) -> None:
    """Console-script entry point."""
    args = _parser().parse_args(argv)
    if args.command == "train":
        code = train(args)
    elif args.command == "call":
        code = call(args.tool, args.arguments)
    else:
        code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    # Skip interpreter teardown: nnU-Net's augmenter threads and CUDA context can
    # hang an exit after the work (and the state file) is already complete.
    os._exit(code)


if __name__ == "__main__":
    main()
