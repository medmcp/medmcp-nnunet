"""Background nnU-Net training: start, monitor, stop and resume.

Training takes hours to days, far beyond any tool-call timeout, so it never runs
inside a tool call. ``start_training`` launches the standalone job entrypoint
(``python -m medmcp_nnunet.job train ...``, also installed as ``medmcp-nnunet-job``)
as a detached process and returns at once; the job writes its state and log under
``<nnunet_dir>/jobs/<job_id>/``. The other tools read only those files and
nnU-Net's own logs and checkpoints, so they work from any container.

Where the job runs depends on the core:

- A core that runs stack jobs says so (``MEDMCP_JOBS=1`` in this container's
  environment). ``start_training`` / ``resume_training`` then validate the call
  and answer with a ``medmcp_job`` request instead of spawning anything; the core
  starts ``medmcp-nnunet-job call <tool> <arguments>`` in a container of its own,
  with the arguments the person approved. That container is outside the core's
  backend pool, so the training keeps running when the chat is idle or closed and
  when the core restarts.
- Otherwise the job is a detached process inside the stack container, and the
  core's backend pool removes that container once it is idle -- 120 s after the
  last tool call by default (a background job does not count as activity), at
  once when another GPU stack needs the slot, and when the core restarts. Such a
  training only runs while the stack keeps being called, and every result says
  so. It is not lost: ``resume_training`` continues from the latest checkpoint.

Either way the tools here follow and stop a job through its files.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from medmcp_nnunet.tools import _jobs, _proc, _worker
from medmcp_nnunet.tools._paths import (
    NnunetDirs,
    find_dataset_name,
    model_folder_name,
    resolve_dirs,
)
from medmcp_nnunet.tools._proc import SMAUGLAB_TRAINER, child_env, read_tail
from medmcp_nnunet.tools.dataset import MIN_CASES_FOR_CV

Device = Literal["auto", "cuda", "mps", "cpu"]
JsonDict = dict[str, Any]

# Processes started by this server, so they can be reaped (no zombies) and signalled.
_LAUNCHED: dict[str, subprocess.Popen[bytes]] = {}

# How long start/resume watch a fresh job for an immediate failure (bad trainer
# name, missing preprocessed data, CUDA unavailable) before returning.
_STARTUP_WATCH_SEC = 20.0

SESSION_WARNING = (
    "Training runs in the background inside the nnU-Net tool container, and MedMCP "
    "removes that container when it is idle: about two minutes after the last nnU-Net "
    "tool call, as soon as another GPU tool is used, and when MedMCP restarts. A "
    "training started from the chat therefore only keeps running while it is being "
    "followed here, which suits short test runs. A full training (hours to days) has to "
    "be started by the administrator as a detached job on the server (README, 'Long "
    "trainings'); training_status and stop_training work on it from any chat. An "
    "interrupted training is not lost: resume_training(job_id) continues from its "
    "latest checkpoint."
)


# Set by a MedMCP core that starts stack jobs itself: it acts on the ``medmcp_job``
# entry of a start/resume result and runs the training in its own container.
JOBS_ENV = "MEDMCP_JOBS"
# Set in that job container; recorded in the job's state so status can say where it runs.
JOB_ID_ENV = "MEDMCP_JOB_ID"

JOB_NOTE = (
    "MedMCP runs this training as a background job in a container of its own. It keeps "
    "running when this chat is idle or closed, while other tools are used, and when "
    "MedMCP restarts; it ends when the training is done, when it is stopped "
    "(stop_training, or Stop in the Tool stacks window), or when the server itself is "
    "shut down. Only one background job runs at a time. A stopped or interrupted "
    "training is not lost: resume_training(job_id) continues from its latest checkpoint."
)


def core_runs_jobs() -> bool:
    """Whether the core offered to run training as a job of its own."""
    return os.environ.get(JOBS_ENV, "").strip() == "1"


class StartTrainingResult(TypedDict):
    """Result of start_training / resume_training."""

    job_id: str
    status: str
    dataset: str
    configuration: str
    fold: str
    trainer: str
    plans: str
    continue_training: bool
    output_folder: str
    log: str
    error: str | None
    note: str
    _render: str
    # Present when the training is handed to the core as a background job: the
    # request on the way out, replaced by the core with what it did about it.
    medmcp_job: NotRequired[dict[str, Any]]


class StopTrainingResult(TypedDict):
    """Result of stop_training."""

    job_id: str
    status: str
    checkpoints: list[str]
    _render: str


def _reap() -> None:
    for jid, proc in list(_LAUNCHED.items()):
        if proc.poll() is not None:
            del _LAUNCHED[jid]


def _fmt_duration(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    s = round(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def _fold_folder(
    dirs: NnunetDirs, dataset: str, trainer: str, plans: str, config: str, fold: str
) -> Path:
    return dirs.results / dataset / model_folder_name(trainer, plans, config) / f"fold_{fold}"


def _check_preprocessed(
    dirs: NnunetDirs, dataset: str, plans: str, configuration: str
) -> dict[str, Any]:
    """Refuse unplanned/unpreprocessed data; return the (inherited) configuration."""
    plans_file = dirs.preprocessed / dataset / f"{plans}.json"
    if not plans_file.is_file():
        raise FileNotFoundError(
            f"{plans_file} not found: run plan_and_preprocess for {dataset} first "
            f"(plans {plans!r})."
        )
    configs: dict[str, Any] = json.loads(plans_file.read_text()).get("configurations", {})
    if configuration not in configs:
        raise ValueError(
            f"Configuration {configuration!r} is not in {plans_file.name}; available: "
            f"{', '.join(sorted(configs))}."
        )
    cfg: dict[str, Any] = configs[configuration]
    parent = cfg.get("inherits_from")
    parent_cfg: dict[str, Any] = dict(configs.get(str(parent), {})) if parent else {}
    data_id = str(cfg.get("data_identifier") or parent_cfg.get("data_identifier") or "")
    if data_id and not (dirs.preprocessed / dataset / data_id).is_dir():
        raise FileNotFoundError(
            f"Preprocessed data for {configuration!r} ({dirs.preprocessed / dataset / data_id}) "
            f"is missing: run plan_and_preprocess with configurations=[{configuration!r}]."
        )
    return {**parent_cfg, **cfg}


def job_argv(dirs: NnunetDirs, request: JsonDict, *, continue_training: bool) -> list[str]:
    """``medmcp-nnunet-job`` arguments (from ``train`` on) for a validated request."""
    cmd = [
        "train",
        "--nnunet-dir",
        str(dirs.root),
        "--dataset",
        str(request["dataset_name"]),
        "--configuration",
        str(request["configuration"]),
        "--fold",
        str(request["fold"]),
        "--trainer",
        str(request["trainer"]),
        "--plans",
        str(request["plans"]),
        "--device",
        str(request["device"]),
        "--checkpoint-every",
        str(request["checkpoint_every"]),
    ]
    if continue_training:
        cmd.append("--continue")
    if request.get("num_workers") is not None:
        cmd += ["--num-workers", str(request["num_workers"])]
    if request.get("pretrained_weights"):
        cmd += ["--pretrained-weights", str(request["pretrained_weights"])]
    if request.get("num_epochs"):
        cmd += ["--num-epochs", str(request["num_epochs"])]
    if request.get("smauglab_config"):
        cmd += ["--smauglab-config", str(request["smauglab_config"])]
    return cmd


def _launch(
    dirs: NnunetDirs,
    job_id: str,
    request: JsonDict,
    *,
    continue_training: bool,
) -> subprocess.Popen[bytes]:
    jdir = _jobs.job_dir(dirs, job_id)
    jdir.mkdir(parents=True, exist_ok=True)
    _jobs.clear_stop(jdir)
    cmd = [
        sys.executable,
        "-m",
        "medmcp_nnunet.job",
        *job_argv(dirs, request, continue_training=continue_training),
    ]
    # When nnU-Net's folders came from the nnUNet_* environment, the job inherits it.
    env = child_env(dirs.env())
    with (jdir / _jobs.LOG_FILE).open("ab") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # own session/group: never gets our stdio, signals
            close_fds=True,
        )
    _LAUNCHED[job_id] = proc
    return proc


def _watch_startup(dirs: NnunetDirs, job_id: str, proc: subprocess.Popen[bytes]) -> JsonDict:
    """Wait briefly for the job to reach 'running', or to fail fast."""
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
            # Exited before writing any state (e.g. the "already running" guard).
            return {
                "status": "failed",
                "error": f"job exited with code {proc.returncode}: "
                + read_tail(jdir / _jobs.LOG_FILE, 800).strip(),
            }
        return {"status": "starting", "error": None}
    return {"status": _jobs.effective_status(state), "error": state.get("error")}


def _start(
    dirs: NnunetDirs,
    request: JsonDict,
    *,
    continue_training: bool,
    allow_concurrent: bool,
) -> StartTrainingResult:
    dataset = str(request["dataset_name"])
    fold = str(request["fold"])
    job_id = _jobs.job_id_for(
        dataset, str(request["configuration"]), fold, str(request["trainer"]), str(request["plans"])
    )
    _reap()
    others = [
        s for s in _jobs.active_jobs(dirs, kinds=_jobs.GPU_KINDS) if s.get("job_id") != job_id
    ]
    if others and not allow_concurrent:
        names = ", ".join(str(s.get("job_id")) for s in others)
        raise RuntimeError(
            f"Another training or prediction job is running ({names}). Two jobs share one "
            "GPU and slow each other down; stop it first, or pass allow_concurrent=True."
        )
    jdir = _jobs.job_dir(dirs, job_id)
    current = _jobs.read_state(jdir)
    if current is not None and _jobs.effective_status(current) in _jobs.ACTIVE:
        raise RuntimeError(f"Job {job_id} is already running; use training_status to follow it.")

    # The predict worker may hold the model and its CUDA context on the same GPU.
    _worker.stop_predict_worker()
    as_job = core_runs_jobs()
    if as_job:
        # The core starts the job (see the module docstring); nothing runs here.
        _jobs.clear_stop(jdir)
        seen: JsonDict = {"status": "requested", "error": None}
    else:
        proc = _launch(dirs, job_id, request, continue_training=continue_training)
        seen = _watch_startup(dirs, job_id, proc)
    out = _fold_folder(
        dirs,
        dataset,
        str(request["trainer"]),
        str(request["plans"]),
        str(request["configuration"]),
        fold,
    )
    status = str(seen["status"])
    error = seen.get("error")
    verb = "Resumed" if continue_training else "Started"
    note = JOB_NOTE if as_job else SESSION_WARNING
    if as_job:
        render = (
            "DISPLAY RULES:\n"
            "Report: job_id, dataset, configuration, fold, trainer, and the output folder.\n"
            "Look at medmcp_job: only if it says started: true was the training "
            f"{verb.lower()}. Then say so and repeat this note verbatim: " + JOB_NOTE + "\n"
            "If medmcp_job does not say started: true, the training was NOT started; say "
            "that plainly and do not claim it is running.\n"
            "NEXT ACTION: Tell the user they can ask for progress at any time "
            "(training_status), also from a new chat. Do not poll in a loop unless the "
            "user asks you to wait."
        )
    else:
        render = (
            "DISPLAY RULES:\n"
            "Report: job_id, status, dataset, configuration, fold, trainer, and the output "
            "folder.\n"
            f"If status is failed, show error and stop. Otherwise say training was "
            f"{verb.lower()} in the background and repeat this note verbatim: "
            + SESSION_WARNING
            + "\n"
            "NEXT ACTION: Tell the user they can ask for progress at any time "
            "(training_status). Do not poll in a loop unless the user asks you to wait."
        )
    result: StartTrainingResult = {
        "job_id": job_id,
        "status": status,
        "dataset": dataset,
        "configuration": str(request["configuration"]),
        "fold": fold,
        "trainer": str(request["trainer"]),
        "plans": str(request["plans"]),
        "continue_training": continue_training,
        "output_folder": str(out),
        "log": str(jdir / _jobs.LOG_FILE),
        "error": str(error) if error else None,
        "note": note,
        "_render": render,
    }
    if as_job:
        result["medmcp_job"] = {"name": job_id}
    return result


def start_training(
    dataset: str | int,
    configuration: str = "3d_fullres",
    fold: str | int = "0",
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans",
    device: Device = "auto",
    checkpoint_every: int = 5,
    num_workers: int | None = None,
    num_epochs: int | None = None,
    smauglab_config: str | None = None,
    pretrained_weights: Path | None = None,
    overwrite: bool = False,
    allow_concurrent: bool = False,
    nnunet_dir: Path | None = None,
) -> StartTrainingResult:
    """Start training one nnU-Net fold in the background and return immediately.

    The dataset must have been planned and preprocessed (plan_and_preprocess) for
    the requested configuration and plans. Returns a ``job_id`` to pass to
    training_status / stop_training / resume_training. The job's state and log are
    written to ``<nnunet_dir>/jobs/<job_id>/``, the model to
    ``<nnunet_dir>/results/<Dataset>/<trainer>__<plans>__<configuration>/fold_<fold>``.

    How long it keeps running is stated in the result's ``note``: with a MedMCP
    that runs background jobs, until it is done or stopped, also when the chat is
    closed; with an older MedMCP only while the nnU-Net tools keep being called
    (about two minutes of silence end it; resume_training continues from the
    latest checkpoint).

    Args:
        dataset: Dataset id (e.g. ``"4"``) or full name (``"Dataset004_Hippocampus"``).
        configuration: ``"2d"``, ``"3d_fullres"`` (default), ``"3d_lowres"`` or
            ``"3d_cascade_fullres"`` (the cascade needs a trained 3d_lowres first).
        fold: Cross-validation fold ``"0"``-``"4"``, or ``"all"`` to train on every
            case (no validation split).
        trainer: nnU-Net trainer class. ``"nnUNetTrainer"`` trains 1000 epochs;
            shorter variants ship with nnU-Net, e.g. ``"nnUNetTrainer_100epochs"``,
            ``"nnUNetTrainer_5epochs"``, ``"nnUNetTrainer_1epoch"``.
        plans: Plans identifier from plan_and_preprocess (default ``"nnUNetPlans"``;
            ResEnc planners produce e.g. ``"nnUNetResEncUNetMPlans"``).
        device: ``"auto"`` (cuda > mps > cpu), or force ``"cuda"`` / ``"mps"`` / ``"cpu"``.
        checkpoint_every: Write ``checkpoint_latest.pth`` every N epochs (nnU-Net's
            own default is 50), bounding the work lost when the job is interrupted.
        num_workers: Data-augmentation worker processes. Default: nnU-Net's (12),
            capped by the container's CPUs; when their batches do not fit the
            container's /dev/shm they go through pipes instead (see README).
            0 = single-threaded.
        num_epochs: Train this many epochs instead of the trainer's own count
            (``nnUNetTrainer``: 1000). Each epoch is 250 iterations.
        smauglab_config: Train with SmaugLab's domain-generalization augmentations
            (trainer ``nnUNetTrainerDAExtGPU``; needs the ``[smauglab]`` extra, which
            the published image has). ``"paper"`` (the "One Sequence to Segment
            Them All" setup), ``"default"`` (SmaugLab's packaged default), the name
            of another config shipped with SmaugLab, or a path to a SmaugLab JSON
            config. The GPU augmentations are 3D only. Models trained this way
            predict without test-time mirroring.
        pretrained_weights: Optional nnU-Net checkpoint to fine-tune from.
        overwrite: Start from scratch even if this fold already has checkpoints
            (they are overwritten). Without it, an existing fold is refused.
        allow_concurrent: Allow starting while another training job is running.
        nnunet_dir: Root holding nnU-Net's raw/preprocessed/results folders.
            Default: ``<workspace>/.medmcp-workspace/nnunet``.

    Returns:
        ``StartTrainingResult`` with the job id and initial status.

    Raises:
        FileNotFoundError: dataset, plans or preprocessed data missing.
        FileExistsError: the fold already has checkpoints and ``overwrite`` is False.
        RuntimeError: another training is running, or this one already is.
    """
    dirs, request = prepare_start(
        dataset=dataset,
        configuration=configuration,
        fold=fold,
        trainer=trainer,
        plans=plans,
        device=device,
        checkpoint_every=checkpoint_every,
        num_workers=num_workers,
        num_epochs=num_epochs,
        smauglab_config=smauglab_config,
        pretrained_weights=pretrained_weights,
        overwrite=overwrite,
        nnunet_dir=nnunet_dir,
    )
    return _start(dirs, request, continue_training=False, allow_concurrent=allow_concurrent)


def prepare_start(
    dataset: str | int,
    configuration: str = "3d_fullres",
    fold: str | int = "0",
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans",
    device: Device = "auto",
    checkpoint_every: int = 5,
    num_workers: int | None = None,
    num_epochs: int | None = None,
    smauglab_config: str | None = None,
    pretrained_weights: Path | None = None,
    overwrite: bool = False,
    allow_concurrent: bool = False,
    nnunet_dir: Path | None = None,
) -> tuple[NnunetDirs, JsonDict]:
    """Validate a ``start_training`` call; return the folders and the job request.

    Shared by the tool and by ``medmcp-nnunet-job call start_training``, which
    runs the same call in the core's job container and so must refuse what the
    tool refuses. ``allow_concurrent`` is accepted (it is one of the call's
    arguments) and not used here.

    Raises:
        As ``start_training``.
    """
    del allow_concurrent
    dirs = resolve_dirs(nnunet_dir)
    dirs.ensure()
    name = find_dataset_name(dirs, dataset)
    conf = _check_preprocessed(dirs, name, plans, configuration)
    smauglab_file = None
    if smauglab_config is not None:
        smauglab_file = _smauglab_config_file(smauglab_config)
        if trainer not in ("nnUNetTrainer", SMAUGLAB_TRAINER):
            raise ValueError(
                f"SmaugLab trains with its own trainer class {SMAUGLAB_TRAINER}; leave "
                f"trainer at its default (got {trainer!r}). Use num_epochs for a shorter run."
            )
        trainer = SMAUGLAB_TRAINER
        payload: dict[str, Any] = json.loads(smauglab_file.read_text())
        gpu_section: dict[str, Any] = payload.get("GPU", {})
        if len(conf.get("patch_size", [])) == 2 and any(not k.startswith("_") for k in gpu_section):
            raise ValueError(
                f"{smauglab_file.name} has GPU augmentations, which are 3D only; "
                f"{configuration!r} is a 2D configuration. Use a 3D configuration or a "
                "config without a GPU section."
            )
    fold = str(fold).strip()
    if fold not in {"0", "1", "2", "3", "4", "all"} and not fold.isdigit():
        raise ValueError(f"fold must be 0-4 or 'all', got {fold!r}")
    _check_enough_cases_for_fold(dirs, name, fold)
    if pretrained_weights is not None and not Path(pretrained_weights).is_file():
        raise FileNotFoundError(f"pretrained_weights not found: {pretrained_weights}")
    _check_epochs(num_epochs)
    out = _fold_folder(dirs, name, trainer, plans, configuration, fold)
    existing = _jobs.checkpoints(out)
    if existing and not overwrite:
        raise FileExistsError(
            f"{out} already has {', '.join(existing)}. Use resume_training to continue "
            "it, or pass overwrite=True to train from scratch (overwrites them)."
        )
    request: JsonDict = {
        "dataset_name": name,
        "configuration": configuration,
        "fold": fold,
        "trainer": trainer,
        "plans": plans,
        "device": device,
        "checkpoint_every": max(1, int(checkpoint_every)),
        "num_workers": num_workers,
        "num_epochs": num_epochs,
        "smauglab_config": str(smauglab_file) if smauglab_file else None,
        "pretrained_weights": str(pretrained_weights) if pretrained_weights else None,
    }
    return dirs, request


SMAUGLAB_CONFIGS = {
    "paper": "transform_params_one-sequence-to-segment-them-all.json",
    "default": "transform_params_gpu.json",
}


def _smauglab_config_file(value: str) -> Path:
    """Resolve an alias, a config name shipped with SmaugLab, or a path."""
    spec = _proc.smauglab_spec()
    if spec is None or not spec.submodule_search_locations:
        raise ValueError(
            "smauglab_config needs SmaugLab, which is not installed here: install "
            "medmcp-nnunet[smauglab] (the published image includes it)."
        )
    shipped = Path(next(iter(spec.submodule_search_locations))) / "configs"
    name = SMAUGLAB_CONFIGS.get(value, value)
    for candidate in (shipped / name, shipped / f"{name}.json", Path(value).expanduser()):
        if candidate.is_file():
            return candidate.resolve()
    available = sorted(p.stem for p in shipped.glob("*.json"))
    raise FileNotFoundError(
        f"No SmaugLab config {value!r}: use 'paper', 'default', a path to a JSON config, "
        f"or one of SmaugLab's shipped configs: {', '.join(available)}"
    )


def _check_enough_cases_for_fold(dirs: NnunetDirs, dataset: str, fold: str) -> None:
    """Refuse a cross-validation fold that nnU-Net cannot split.

    Without a ``splits_final.json``, nnU-Net builds a 5-fold split with sklearn's
    KFold when training starts, which raises for fewer than 5 cases -- in the
    background job, after the call returned. Counted from the raw ``labelsTr``.
    """
    if fold == "all" or (dirs.preprocessed / dataset / "splits_final.json").is_file():
        return
    labels_tr = dirs.raw / dataset / "labelsTr"
    if not labels_tr.is_dir():
        return
    n = sum(1 for p in labels_tr.iterdir() if p.is_file() and not p.name.startswith("."))
    if 0 < n < MIN_CASES_FOR_CV:
        raise ValueError(
            f"{dataset} has only {n} training case(s); nnU-Net's 5-fold cross-validation "
            f"needs at least {MIN_CASES_FOR_CV}, so fold {fold} would fail when the job "
            "starts. Train with fold='all' (every case, no validation split; the Dice it "
            "reports is on training data) or add cases."
        )


def _check_epochs(num_epochs: int | None) -> None:
    if num_epochs is not None and not 1 <= num_epochs <= 10000:
        raise ValueError(f"num_epochs must be between 1 and 10000, got {num_epochs}")


def resume_training(
    job_id: str,
    device: Device | None = None,
    num_workers: int | None = None,
    checkpoint_every: int | None = None,
    num_epochs: int | None = None,
    allow_concurrent: bool = False,
    nnunet_dir: Path | None = None,
) -> StartTrainingResult:
    """Continue an interrupted or stopped training job from its latest checkpoint.

    Uses nnU-Net's continue-training, which loads ``checkpoint_final.pth``, else
    ``checkpoint_latest.pth``, else ``checkpoint_best.pth`` from the fold folder,
    and carries on from that checkpoint's epoch. A job that already finished
    training but not its final validation runs just the validation. Returns
    immediately, like start_training.

    Args:
        job_id: Job id from start_training / training_status.
        device: Override the device (default: what the job used before).
        num_workers: Override the number of augmentation workers.
        checkpoint_every: Override the checkpoint interval (epochs).
        num_epochs: Override the total epoch count, e.g. to extend a finished run
            (the learning-rate schedule is recomputed for the new total).
        allow_concurrent: Allow resuming while another training job is running.
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

    Returns:
        ``StartTrainingResult`` for the relaunched job.

    Raises:
        FileNotFoundError: no such job.
        RuntimeError: the job is still running.
    """
    dirs, request = prepare_resume(
        job_id=job_id,
        device=device,
        num_workers=num_workers,
        checkpoint_every=checkpoint_every,
        num_epochs=num_epochs,
        nnunet_dir=nnunet_dir,
    )
    return _start(dirs, request, continue_training=True, allow_concurrent=allow_concurrent)


def prepare_resume(
    job_id: str,
    device: Device | None = None,
    num_workers: int | None = None,
    checkpoint_every: int | None = None,
    num_epochs: int | None = None,
    allow_concurrent: bool = False,
    nnunet_dir: Path | None = None,
) -> tuple[NnunetDirs, JsonDict]:
    """Validate a ``resume_training`` call; return the folders and the job request.

    Shared by the tool and by ``medmcp-nnunet-job call resume_training``.

    Raises:
        As ``resume_training``.
    """
    del allow_concurrent
    dirs = resolve_dirs(nnunet_dir)
    jdir = _jobs.job_dir(dirs, job_id)
    state = _jobs.read_state(jdir)
    if state is None:
        raise FileNotFoundError(f"No job {job_id!r} under {dirs.jobs}")
    status = _jobs.effective_status(state)
    if status in _jobs.ACTIVE:
        raise RuntimeError(f"Job {job_id} is still {status}; nothing to resume.")
    request: JsonDict = dict(state.get("request", {}))
    if not request:
        raise RuntimeError(f"Job {job_id} has no recorded request; start it again instead.")
    if device is not None:
        request["device"] = device
    if num_workers is not None:
        request["num_workers"] = num_workers
    if checkpoint_every is not None:
        request["checkpoint_every"] = max(1, int(checkpoint_every))
    _check_epochs(num_epochs)
    if num_epochs is not None:
        request["num_epochs"] = num_epochs
    request["pretrained_weights"] = None  # nnU-Net refuses --c together with weights
    return dirs, request


def _job_summary(dirs: NnunetDirs, state: JsonDict, *, detailed: bool) -> JsonDict:
    status = _jobs.effective_status(state)
    req: JsonDict = state.get("request", {})
    dataset = str(req.get("dataset_name", "?"))
    out = (
        Path(str(state["output_folder"]))
        if state.get("output_folder")
        else _fold_folder(
            dirs,
            dataset,
            str(req.get("trainer", "nnUNetTrainer")),
            str(req.get("plans", "nnUNetPlans")),
            str(req.get("configuration", "?")),
            str(req.get("fold", "?")),
        )
    )
    progress = _jobs.parse_progress(out)
    num_epochs = state.get("num_epochs")
    done_epochs = int(progress["epochs_completed"])
    eta = None
    if status in {"running", "starting"} and isinstance(num_epochs, int):
        mean = progress.get("mean_epoch_time_sec")
        if isinstance(mean, (int, float)):
            eta = max(0, num_epochs - done_epochs) * float(mean)
    started = state.get("started_at")
    finished = state.get("finished_at")
    now = time.time()
    elapsed = None
    if isinstance(started, (int, float)):
        end = finished if isinstance(finished, (int, float)) else now
        if status == "interrupted":
            hb = state.get("heartbeat_at")
            end = hb if isinstance(hb, (int, float)) else end
        elapsed = float(end) - float(started)
    summary: JsonDict = {
        "job_id": state.get("job_id"),
        "status": status,
        "dataset": dataset,
        "configuration": req.get("configuration"),
        "fold": req.get("fold"),
        "trainer": req.get("trainer"),
        "plans": req.get("plans"),
        "epoch": done_epochs,
        "num_epochs": num_epochs,
        "train_loss": progress["train_loss"],
        "val_loss": progress["val_loss"],
        "pseudo_dice": progress["pseudo_dice"],
        "best_ema_pseudo_dice": progress["best_ema_pseudo_dice"],
        "mean_epoch_time_sec": progress["mean_epoch_time_sec"],
        "eta": _fmt_duration(eta),
        "elapsed_this_attempt": _fmt_duration(elapsed),
        "validation_dice": state.get("validation_dice", progress["final_validation_dice"]),
        "checkpoints": _jobs.checkpoints(out),
        "output_folder": str(out),
        # "background job": a container of its own that outlives the chat;
        # "tool container": ends when MedMCP removes the idle nnU-Net container.
        "runs_in": "background job" if state.get("core_job_id") else "tool container",
    }
    hb = state.get("heartbeat_at")
    if status in _jobs.ACTIVE and isinstance(hb, (int, float)):
        summary["heartbeat_age_sec"] = round(now - float(hb), 1)
    if detailed:
        summary.update(
            {
                "device": state.get("device"),
                "num_workers": state.get("num_workers"),
                "workers_note": state.get("workers_note"),
                "batch_transport": state.get("batch_transport"),
                "attempts": len(state.get("attempts", [])),
                "progress_png": str(out / "progress.png")
                if (out / "progress.png").is_file()
                else None,
                "log": state.get("log"),
                "error": state.get("error"),
            }
        )
        if status in {"failed", "interrupted", "stopped"}:
            summary["log_tail"] = read_tail(Path(str(state.get("log", ""))), 1500)
    return summary


def training_status(job_id: str | None = None, nnunet_dir: Path | None = None) -> dict[str, Any]:
    """Report the progress of a training job, or list all jobs.

    Reads only files under the workspace (the job's state file and nnU-Net's own
    training log and checkpoints), so it works in any session, including after the
    container that ran the job is gone. A job whose process is gone while its state
    still says running is reported as ``interrupted`` (its container was removed);
    resume it with resume_training.

    Args:
        job_id: Job to report on. Omit to list every job with a one-line summary.
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

    Returns:
        For one job: status (starting / running / validating / done / failed /
        stopped / interrupted), epoch and num_epochs, latest train/val loss, pseudo
        Dice per class, best EMA pseudo Dice, mean epoch time, ETA, checkpoints, the
        validation Dice once finished, and paths to progress.png and the log. Without
        ``job_id``: ``jobs``, a list of shorter summaries.
    """
    dirs = resolve_dirs(nnunet_dir)
    _reap()
    hint = (
        "If a job is interrupted or stopped, offer resume_training(job_id). A job whose "
        "runs_in is 'background job' keeps running without the chat; one whose runs_in is "
        "'tool container' is interrupted when the nnU-Net tools have not been called for "
        "about two minutes."
    )
    if job_id is None:
        jobs: list[JsonDict] = []
        if dirs.jobs.is_dir():
            for jdir in sorted(dirs.jobs.iterdir()):
                state = _jobs.read_state(jdir)
                if state is not None and _jobs.kind_of(state) == "train":
                    jobs.append(_job_summary(dirs, state, detailed=False))
        return {
            "nnunet_dir": str(dirs.root),
            "jobs": jobs,
            "_render": (
                "DISPLAY RULES:\nShow a table: job_id, status, epoch/num_epochs, "
                "best_ema_pseudo_dice, eta. Say 'no training jobs' if empty.\n" + hint
            ),
        }
    state = _jobs.read_state(_jobs.job_dir(dirs, job_id))
    if state is None:
        raise FileNotFoundError(f"No job {job_id!r} under {dirs.jobs}")
    summary = _job_summary(dirs, state, detailed=True)
    summary["_render"] = (
        "DISPLAY RULES:\nReport status, epoch/num_epochs, latest train_loss and val_loss, "
        "pseudo_dice per class, best_ema_pseudo_dice, mean epoch time, ETA, and the "
        "progress_png path (the viewer can open it). Omit null fields.\n"
        "If status is done: report validation_dice (mean foreground Dice on this fold's "
        "validation cases) and offer predict or export_model.\n"
        "If failed: show error and the relevant part of log_tail.\n"
        "If interrupted: say the container that ran it is gone (runs_in 'tool container': "
        "it was idle for two minutes or MedMCP restarted; runs_in 'background job': it "
        "was stopped from outside or the server was shut down) and nothing is lost; offer "
        "resume_training.\n"
        "If heartbeat_age_sec is over 20, the job may have just died with its container; it "
        f"is reported interrupted once the heartbeat is {_jobs.STALE_AFTER_SEC:.0f}s old.\n"
        "NEXT ACTION: answer the user; do not poll repeatedly unless asked to wait."
    )
    return summary


def stop_training(job_id: str, nnunet_dir: Path | None = None) -> StopTrainingResult:
    """Stop a running training job.

    The fold's checkpoints stay on disk; resume_training continues from the latest
    one (written every ``checkpoint_every`` epochs). Works from any session: the job
    polls for a stop request in its folder and terminates itself; a job started by
    this session is additionally signalled directly.

    Args:
        job_id: Job id from start_training / training_status.
        nnunet_dir: Root holding nnU-Net's folders (default
            ``<workspace>/.medmcp-workspace/nnunet``).

    Returns:
        ``StopTrainingResult`` with the status after the stop attempt.
    """
    dirs = resolve_dirs(nnunet_dir)
    jdir = _jobs.job_dir(dirs, job_id)
    state = _jobs.read_state(jdir)
    if state is None:
        raise FileNotFoundError(f"No job {job_id!r} under {dirs.jobs}")
    status = _jobs.effective_status(state)
    if status in _jobs.ACTIVE:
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
        if status in _jobs.ACTIVE:
            status = "stop requested"
    out = Path(str(state["output_folder"])) if state.get("output_folder") else None
    return {
        "job_id": job_id,
        "status": status,
        "checkpoints": _jobs.checkpoints(out) if out else [],
        "_render": (
            "DISPLAY RULES:\nReport job_id, status and the checkpoints kept.\n"
            "NEXT ACTION: tell the user resume_training(job_id) continues from the "
            "latest checkpoint."
        ),
    }
