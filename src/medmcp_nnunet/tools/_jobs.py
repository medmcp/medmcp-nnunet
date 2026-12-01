"""Background-job records: everything lives in files under the workspace.

A training job is a standalone process (``medmcp-nnunet-job train ...``, see
:mod:`medmcp_nnunet.job`) that needs nothing from the MCP server. It records its
life in ``<nnunet_dir>/jobs/<job_id>/``:

- ``state.json`` -- written by the job: status, pid, hostname, timestamps, exit
  code, error, a heartbeat refreshed every few seconds, and the request it ran.
- ``job.log`` -- the job's stdout/stderr (nnU-Net's own console output included).
- ``stop_requested`` -- created by ``stop_training``; the job polls for it.

The MCP tools only ever *read* these files (plus nnU-Net's own training log and
checkpoints), never in-process state, so status works from any container that
mounts the workspace: the one that started the job, a later session's, or a future
core-managed job container. A job whose state still says it is running but whose
heartbeat has gone stale is reported as interrupted -- its container was recycled.
"""

import contextlib
import json
import os
import re
import socket
import time
from pathlib import Path
from typing import Any, Literal, cast

from medmcp_nnunet.tools._paths import NnunetDirs

JsonDict = dict[str, Any]

STATE_FILE = "state.json"
LOG_FILE = "job.log"
STOP_FILE = "stop_requested"

# The job refreshes its heartbeat this often; a heartbeat older than STALE_AFTER_SEC
# means the process is gone (its container was stopped or it was killed hard). Seen
# from another container this is the only signal, so a job whose container just died
# still reads as running for up to STALE_AFTER_SEC.
HEARTBEAT_SEC = 10.0
STALE_AFTER_SEC = 45.0

ACTIVE = frozenset({"starting", "running", "validating"})
Status = Literal[
    "starting", "running", "validating", "done", "failed", "stopped", "interrupted", "unknown"
]

_SAFE = re.compile(r"[^A-Za-z0-9_.\-]+")


#: Job kinds that use the GPU (a preprocessing job does not).
GPU_KINDS = frozenset({"train", "predict"})


def safe_id(raw: str) -> str:
    """A job id usable as a folder name."""
    return _SAFE.sub("_", raw)


def kind_of(state: JsonDict) -> str:
    """``train``, ``predict`` or ``preprocess`` (records from before kinds were train)."""
    return str(state.get("kind") or "train")


def job_id_for(dataset_name: str, configuration: str, fold: str, trainer: str, plans: str) -> str:
    """Deterministic job id for one model + fold, so a resume finds the same record."""
    raw = f"{dataset_name}__{configuration}__fold{fold}__{trainer}__{plans}"
    return _SAFE.sub("_", raw)


def job_dir(dirs: NnunetDirs, job_id: str) -> Path:
    """Folder holding one job's state and log.

    Raises:
        ValueError: ``job_id`` is not a plain folder name.
    """
    if not job_id or _SAFE.search(job_id) or job_id in {".", ".."}:
        raise ValueError(f"invalid job id: {job_id!r}")
    return dirs.jobs / job_id


def read_state(jdir: Path) -> JsonDict | None:
    """Return the job's ``state.json`` contents, or None if missing/unreadable."""
    try:
        return cast("JsonDict", json.loads((jdir / STATE_FILE).read_text()))
    except (OSError, json.JSONDecodeError):
        return None


def write_state(jdir: Path, state: JsonDict) -> None:
    """Atomically replace the job's ``state.json``."""
    jdir.mkdir(parents=True, exist_ok=True)
    tmp = jdir / f".{STATE_FILE}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(state, indent=2, default=str))
    tmp.replace(jdir / STATE_FILE)


def pid_alive_here(state: JsonDict) -> bool:
    """Whether the job's pid is alive *in this container* (same hostname).

    A zombie (exited, not yet reaped) counts as dead.
    """
    pid = state.get("pid")
    if not isinstance(pid, int) or state.get("hostname") != socket.gethostname():
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    # Field 3 (after the parenthesised comm) is the state letter; Z = zombie.
    after = stat.rsplit(")", 1)[-1].split()
    return bool(after) and after[0] not in {"Z", "X"}


def effective_status(state: JsonDict | None, now: float | None = None) -> Status:
    """Status as reported to the user, turning a dead 'running' job into 'interrupted'."""
    if state is None:
        return "unknown"
    status = str(state.get("status", "unknown"))
    if status not in ACTIVE:
        return cast("Status", status) if status in {"done", "failed", "stopped"} else "unknown"
    if state.get("hostname") == socket.gethostname():
        # Started in this very container: the pid is authoritative.
        return cast("Status", status) if pid_alive_here(state) else "interrupted"
    now = time.time() if now is None else now
    heartbeat = state.get("heartbeat_at")
    if isinstance(heartbeat, (int, float)) and now - float(heartbeat) < STALE_AFTER_SEC:
        # Alive elsewhere (another container sharing this workspace), or just
        # between heartbeats.
        return cast("Status", status)
    return "interrupted"


def active_jobs(
    dirs: NnunetDirs, now: float | None = None, kinds: frozenset[str] | None = None
) -> list[JsonDict]:
    """States of every job under ``dirs`` that is starting/running/validating.

    ``kinds`` limits it to those kinds of job (see :func:`kind_of`).
    """
    found: list[JsonDict] = []
    if not dirs.jobs.is_dir():
        return found
    for jdir in sorted(dirs.jobs.iterdir()):
        state = read_state(jdir)
        if state is None or (kinds is not None and kind_of(state) not in kinds):
            continue
        if effective_status(state, now) in ACTIVE:
            found.append(state)
    return found


def request_stop(jdir: Path) -> None:
    """Ask a running job to stop (it polls for this file every heartbeat)."""
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / STOP_FILE).write_text(str(time.time()))


def clear_stop(jdir: Path) -> None:
    """Remove a stale stop request before (re)starting a job."""
    with contextlib.suppress(FileNotFoundError):
        (jdir / STOP_FILE).unlink()


# ── nnU-Net training-log parsing ────────────────────────────────────────────────

# nnU-Net prefixes every log line with a datetime: "2026-10-14 15:03:11.123456: ".
_PREFIX = r"^\d{4}-\d{2}-\d{2} [\d:.]+: "
_EPOCH = re.compile(_PREFIX + r"Epoch (\d+)\s*$", re.M)
_TRAIN = re.compile(_PREFIX + r"train_loss (\S+)", re.M)
_VAL = re.compile(_PREFIX + r"val_loss (\S+)", re.M)
_DICE = re.compile(_PREFIX + r"Pseudo dice (.*)$", re.M)
_TIME = re.compile(_PREFIX + r"Epoch time: ([\d.]+) s", re.M)
_BEST = re.compile(_PREFIX + r"Yayy! New best EMA pseudo Dice: (\S+)", re.M)
_FINAL = re.compile(r"Mean Validation Dice:\s+(\S+)")
# Numbers inside "[np.float32(0.81), np.float32(nan)]" or "[0.81, nan]". The
# lookbehind keeps the "32" of "float32" out.
_NUM = re.compile(r"(?<![A-Za-z\d])(?:-?\d+\.\d+(?:[eE][-+]?\d+)?|-?\d+(?![\d(])|nan)")


def _floats(text: str) -> list[float | None]:
    out: list[float | None] = []
    for tok in _NUM.findall(text):
        out.append(None if tok == "nan" else float(tok))
    return out


def _num(text: str) -> float | None:
    vals = _floats(text)
    return vals[0] if vals else None


def training_logs(output_folder: Path) -> list[Path]:
    """nnU-Net's ``training_log_*.txt`` files in a fold folder, oldest first.

    Sorted by modification time: the names embed an unpadded month/day, so they do
    not sort chronologically as strings.
    """
    if not output_folder.is_dir():
        return []
    return sorted(output_folder.glob("training_log_*.txt"), key=lambda p: p.stat().st_mtime)


def parse_progress(output_folder: Path) -> JsonDict:
    """Summarise training progress from nnU-Net's own log files in a fold folder.

    Returns a dict with ``epochs_completed`` (count of finished epochs, i.e. last
    finished epoch index + 1), the last ``train_loss`` / ``val_loss``,
    ``pseudo_dice`` per foreground class, ``best_ema_pseudo_dice``,
    ``mean_epoch_time_sec`` (over the last 10 epochs) and ``final_validation_dice``
    when the post-training validation has run.
    """
    logs = training_logs(output_folder)
    text = "\n".join(p.read_text(errors="replace") for p in logs)
    result: JsonDict = {
        "epochs_completed": 0,
        "train_loss": None,
        "val_loss": None,
        "pseudo_dice": None,
        "best_ema_pseudo_dice": None,
        "mean_epoch_time_sec": None,
        "final_validation_dice": None,
        "training_logs": [str(p) for p in logs],
    }
    if not text:
        return result
    # An epoch counts as completed once its "Epoch time" line is written; pair each
    # timing line with the most recent "Epoch N" header before it.
    epochs = [(m.start(), int(m.group(1))) for m in _EPOCH.finditer(text)]
    times = [(m.start(), float(m.group(1))) for m in _TIME.finditer(text)]
    last_done = -1
    for pos, _ in times:
        headers = [e for p, e in epochs if p < pos]
        if headers:
            last_done = headers[-1]
    result["epochs_completed"] = last_done + 1
    if times:
        recent = [t for _, t in times[-10:]]
        result["mean_epoch_time_sec"] = round(sum(recent) / len(recent), 2)
    if m := list(_TRAIN.finditer(text)):
        result["train_loss"] = _num(m[-1].group(1))
    if m := list(_VAL.finditer(text)):
        result["val_loss"] = _num(m[-1].group(1))
    if m := list(_DICE.finditer(text)):
        result["pseudo_dice"] = _floats(m[-1].group(1))
    if m := list(_BEST.finditer(text)):
        result["best_ema_pseudo_dice"] = _num(m[-1].group(1))
    if m := list(_FINAL.finditer(text)):
        result["final_validation_dice"] = _num(m[-1].group(1))
    return result


def checkpoints(output_folder: Path) -> list[str]:
    """Names of the nnU-Net checkpoints present in a fold folder."""
    names = ("checkpoint_final.pth", "checkpoint_latest.pth", "checkpoint_best.pth")
    return [n for n in names if (output_folder / n).is_file()]
