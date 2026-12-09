"""Background jobs for prediction batches and planning/preprocessing.

Both run through the same machinery as training (:mod:`medmcp_nnunet.job`, state
under ``<nnunet_dir>/jobs/<job_id>/``): with a core that runs stack jobs
(``MEDMCP_JOBS=1``) the tool answers with a ``medmcp_job`` request and the core
runs ``medmcp-nnunet-job call <tool> '<arguments>'`` in a container of its own;
otherwise the tool spawns that same command as a detached process here.
``job_status`` and ``stop_job`` follow and stop any job from its files.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from medmcp_nnunet.tools import _jobs, _worker
from medmcp_nnunet.tools._paths import NnunetDirs, resolve_dirs
from medmcp_nnunet.tools._proc import child_env, read_tail

JsonDict = dict[str, Any]

JOBS_ENV = "MEDMCP_JOBS"
_LAUNCHED: dict[str, subprocess.Popen[bytes]] = {}
_STARTUP_WATCH_SEC = 20.0

JOB_NOTE = (
    "MedMCP runs this as a background job in a container of its own. It keeps running "
    "when this chat is idle or closed and when MedMCP restarts, until it is done or "
    "stopped (stop_job, or Stop in the Tool stacks window). Only one background job runs "
    "at a time."
)
SESSION_NOTE = (
    "This runs in the background inside the nnU-Net tool container, which MedMCP removes "
    "about two minutes after the last nnU-Net tool call: it only keeps running while "
    "job_status is called now and then. Nothing done is lost when it is interrupted."
)


def core_runs_jobs() -> bool:
    """Whether the core offered to run jobs itself."""
    return os.environ.get(JOBS_ENV, "").strip() == "1"


def _reap() -> None:
    for jid, proc in list(_LAUNCHED.items()):
        if proc.poll() is not None:
            del _LAUNCHED[jid]


def _json_args(arguments: JsonDict) -> str:
    return json.dumps({k: v for k, v in arguments.items() if v is not None}, default=str)


def _watch(dirs: NnunetDirs, job_id: str, proc: subprocess.Popen[bytes]) -> JsonDict:
    """Wait briefly for the job to start running, or to fail fast."""
    jdir = _jobs.job_dir(dirs, job_id)
    deadline = time.monotonic() + _STARTUP_WATCH_SEC
    state: JsonDict | None = None
    while time.monotonic() < deadline:
        state = _jobs.read_state(jdir)
        if state is not None and state.get("pid") == proc.pid and state.get("status") != "starting":
            break
        if proc.poll() is not None:
            state = _jobs.read_state(jdir)
            break
        time.sleep(0.5)
    if state is None or state.get("pid") != proc.pid:
        if proc.poll() is not None:
            return {
                "status": "failed",
                "error": f"job exited with code {proc.returncode}: "
                + read_tail(jdir / _jobs.LOG_FILE, 800).strip(),
            }
        return {"status": "starting", "error": None}
    return {"status": _jobs.effective_status(state), "error": state.get("error")}


def start(
    dirs: NnunetDirs,
    job_id: str,
    tool: str,
    arguments: JsonDict,
    *,
    gpu: bool,
    allow_concurrent: bool = False,
) -> JsonDict:
    """Start ``tool``'s call as a background job; ``status``, ``error``, ``note``, ``log``.

    Raises:
        RuntimeError: this job already runs, or (``gpu``) another GPU job does.
    """
    _reap()
    dirs.ensure()
    jdir = _jobs.job_dir(dirs, job_id)
    current = _jobs.read_state(jdir)
    if current is not None and _jobs.effective_status(current) in _jobs.ACTIVE:
        raise RuntimeError(f"Job {job_id} is already running; follow it with job_status.")
    if gpu:
        others = [
            s for s in _jobs.active_jobs(dirs, kinds=_jobs.GPU_KINDS) if s.get("job_id") != job_id
        ]
        if others and not allow_concurrent:
            names = ", ".join(str(s.get("job_id")) for s in others)
            raise RuntimeError(
                f"Another GPU job is running ({names}). Two jobs share one GPU and slow each "
                "other down; wait for it or stop it, or pass allow_concurrent=True."
            )
        # The predict worker may hold a model and its CUDA context on the same GPU.
        _worker.stop_predict_worker()
    log = str(jdir / _jobs.LOG_FILE)
    if core_runs_jobs():
        _jobs.clear_stop(jdir)
        return {
            "status": "requested",
            "error": None,
            "note": JOB_NOTE,
            "log": log,
            "medmcp_job": {"name": job_id},
        }
    jdir.mkdir(parents=True, exist_ok=True)
    _jobs.clear_stop(jdir)
    cmd = [sys.executable, "-m", "medmcp_nnunet.job", "call", tool, _json_args(arguments)]
    with (jdir / _jobs.LOG_FILE).open("ab") as fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            # Not dirs.env(): the job resolves nnU-Net's folders itself, as this call
            # did, and sets nnU-Net's variables for its work (job.run_work). Given here,
            # they would make it take them for a host's own nnU-Net setup and keep its
            # record in <root>/medmcp_jobs, where job_status does not look.
            env=child_env(),
            start_new_session=True,
            close_fds=True,
        )
    _LAUNCHED[job_id] = proc
    seen = _watch(dirs, job_id, proc)
    return {**seen, "note": SESSION_NOTE, "log": log}


def started_render(started: JsonDict, *, what: str, report: str, resume: str) -> str:
    """Display rules for a job start (core job or in-container)."""
    if started.get("medmcp_job"):
        return (
            "DISPLAY RULES:\n"
            f"Report: {report}.\n"
            f"Look at medmcp_job: only if it says started: true was the {what} started. Then "
            "say so and repeat note. If it does not say started: true, the job was NOT "
            "started; say that plainly.\n"
            "NEXT ACTION: tell the user the job_id, where the results go, and that "
            "job_status(job_id) shows progress at any time, also from a new chat. Do not poll "
            f"in a loop unless asked to wait. If it is stopped or interrupted: {resume}."
        )
    return (
        "DISPLAY RULES:\n"
        f"Report: {report}, and status.\n"
        f"If status is failed, show error and stop. Otherwise say the {what} runs in the "
        "background and repeat note.\n"
        "NEXT ACTION: tell the user the job_id, where the results go, and that "
        "job_status(job_id) shows progress. If it is stopped or interrupted: "
        f"{resume}."
    )


# ── status ───────────────────────────────────────────────────────────────────────


def _elapsed(state: JsonDict, status: str) -> float | None:
    started = state.get("started_at")
    if not isinstance(started, int | float):
        return None
    end = state.get("finished_at")
    if not isinstance(end, int | float):
        hb = state.get("heartbeat_at")
        end = hb if status == "interrupted" and isinstance(hb, int | float) else time.time()
    return round(float(end) - float(started), 1)


def _minutes(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    m = round(seconds / 60)
    return f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"


def _predict_summary(state: JsonDict, status: str) -> JsonDict:
    progress: JsonDict = dict(state.get("progress") or {})
    request: JsonDict = dict(state.get("request") or {})
    total = int(progress.get("total") or len(request.get("cases", [])))
    done = int(progress.get("done") or 0)
    failed: list[JsonDict] = [
        *list(state.get("precheck_failed") or []),
        *list(state.get("failed_cases") or []),
    ]
    mean = progress.get("case_sec_mean")
    eta = None
    if status in _jobs.ACTIVE and isinstance(mean, int | float):
        eta = _minutes(max(0, total - done) * float(mean))
    return {
        "dataset": state.get("dataset"),
        "model_dir": state.get("model_dir"),
        "output_dir": state.get("output_dir"),
        "source": state.get("source"),
        "phase": state.get("phase"),
        "found": state.get("found"),
        "skipped_before_start": state.get("skipped_before_start"),
        "to_predict": total,
        "done": done,
        "written": int(progress.get("written") or 0),
        "skipped": int(progress.get("skipped") or 0),
        "failed": len(failed),
        "failed_cases": failed[:50],
        "current_case": progress.get("current"),
        "case_sec_mean": mean,
        "eta": eta,
        "device": state.get("device"),
        # Segmentations the job wrote (each with a .json sidecar and a _dseg.tsv).
        "outputs": list(dict(state.get("result") or {}).get("outputs") or [])[:50],
    }


def _summary(dirs: NnunetDirs, state: JsonDict, *, detailed: bool) -> JsonDict:
    status = _jobs.effective_status(state)
    kind = _jobs.kind_of(state)
    out: JsonDict = {
        "job_id": state.get("job_id"),
        "kind": kind,
        "status": status,
        "elapsed": _minutes(_elapsed(state, status)),
        "runs_in": "background job" if state.get("core_job_id") else "tool container",
    }
    if kind == "predict":
        out.update(_predict_summary(state, status))
    elif kind == "preprocess":
        from medmcp_nnunet.tools.dataset import preprocess_progress

        req: JsonDict = dict(state.get("request") or {})
        out.update(
            {
                "dataset": req.get("dataset_name"),
                "configurations": req.get("configurations"),
                "num_processes": req.get("num_processes"),
                "num_processes_note": req.get("num_processes_note"),
                "progress": preprocess_progress(state).get("text"),
            }
        )
        if status == "done":
            out["result"] = state.get("result")
    else:
        from medmcp_nnunet.tools.training import training_status

        if detailed:
            return {**training_status(str(state.get("job_id")), dirs.root), "kind": "train"}
        req = dict(state.get("request") or {})
        out.update({"dataset": req.get("dataset_name"), "fold": req.get("fold")})
    if detailed:
        out["log"] = state.get("log")
        out["error"] = state.get("error")
        if status in {"failed", "interrupted", "stopped"}:
            out["log_tail"] = read_tail(Path(str(state.get("log", ""))), 1500)
    return out


def job_status(job_id: str | None = None, nnunet_dir: Path | None = None) -> dict[str, Any]:
    """Report the progress of a background job (prediction, preprocessing or training).

    Reads only the job's files under the workspace, so it works in any session.
    For a prediction: cases done / to predict, written, skipped, failed with the
    reason per case, the current case, ETA and the output folder. For
    plan_and_preprocess: the configurations, worker processes, cases preprocessed,
    and when done the plans summary. For a training: what training_status says.
    A job whose process is gone is ``interrupted``.

    Args:
        job_id: Job to report on (from start_prediction, plan_and_preprocess or
            start_training). Omit to list every job.
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

    Returns:
        One job's status and progress, or ``jobs``: a list of short summaries.
    """
    dirs = resolve_dirs(nnunet_dir)
    _reap()
    if job_id is None:
        jobs: list[JsonDict] = []
        if dirs.jobs.is_dir():
            for jdir in sorted(dirs.jobs.iterdir()):
                state = _jobs.read_state(jdir)
                if state is not None:
                    jobs.append(_summary(dirs, state, detailed=False))
        return {
            "nnunet_dir": str(dirs.root),
            "jobs": jobs,
            "_render": (
                "DISPLAY RULES:\nShow a table: job_id, kind, status, progress (done/to_predict "
                "for predictions, epoch for trainings), eta. Say 'no jobs' if empty."
            ),
        }
    state = _jobs.read_state(_jobs.job_dir(dirs, job_id))
    if state is None:
        raise FileNotFoundError(f"No job {job_id!r} under {dirs.jobs}")
    summary = _summary(dirs, state, detailed=True)
    if summary.get("kind") == "train":
        return summary
    summary["_render"] = (
        "DISPLAY RULES:\nReport status and progress; omit null fields.\n"
        "Prediction: done/to_predict, written, skipped, failed (with the reason of every "
        "failed case), eta and output_dir. When done: say where the segmentations are and "
        "offer to open one in the viewer.\n"
        "Preprocessing: configurations, num_processes, progress; when done, the plans and "
        "a table of result.configurations, then ask which configuration and fold to train.\n"
        "If failed: show error and the relevant part of log_tail. If interrupted or stopped: "
        "a prediction continues by calling start_prediction again with the same arguments "
        "(finished cases are skipped); preprocessing by calling plan_and_preprocess again.\n"
        "NEXT ACTION: answer the user; do not poll repeatedly unless asked to wait."
    )
    return summary


def stop(dirs: NnunetDirs, job_id: str) -> tuple[str, JsonDict]:
    """Ask a job to stop (file + signal if it runs here); its status after, and state.

    Raises:
        FileNotFoundError: no such job.
    """
    jdir = _jobs.job_dir(dirs, job_id)
    state = _jobs.read_state(jdir)
    if state is None:
        raise FileNotFoundError(f"No job {job_id!r} under {dirs.jobs}")
    status = _jobs.effective_status(state)
    if status not in _jobs.ACTIVE:
        return status, state
    _jobs.request_stop(jdir)
    pid = state.get("pid")
    if _jobs.pid_alive_here(state) and isinstance(pid, int):
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + _jobs.HEARTBEAT_SEC * 3
    while time.monotonic() < deadline:
        _reap()
        state = _jobs.read_state(jdir) or state
        if _jobs.effective_status(state) not in _jobs.ACTIVE:
            break
        time.sleep(0.5)
    else:
        if _jobs.pid_alive_here(state) and isinstance(pid, int):
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                os.kill(pid, signal.SIGKILL)
            _reap()
    status = _jobs.effective_status(state)
    return ("stop requested" if status in _jobs.ACTIVE else status), state


def stop_job(job_id: str, nnunet_dir: Path | None = None) -> dict[str, Any]:
    """Stop a background job: a prediction, a preprocessing or a training.

    Segmentations already written stay; calling start_prediction again with the
    same arguments continues with the remaining cases. A training keeps its
    checkpoints (resume_training continues it).

    Args:
        job_id: Job id from start_prediction / plan_and_preprocess / start_training.
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

    Returns:
        ``job_id``, ``kind`` and the status after the stop attempt.
    """
    dirs = resolve_dirs(nnunet_dir)
    status, state = stop(dirs, job_id)
    kind = _jobs.kind_of(state)
    nxt = {
        "predict": "start_prediction with the same arguments continues with the cases "
        "not yet written",
        "preprocess": "plan_and_preprocess again redoes the preprocessing",
        "train": "resume_training(job_id) continues from the latest checkpoint",
    }[kind if kind in {"predict", "preprocess"} else "train"]
    return {
        "job_id": job_id,
        "kind": kind,
        "status": status,
        "_render": f"DISPLAY RULES:\nReport job_id and status.\nNEXT ACTION: say that {nxt}.",
    }
