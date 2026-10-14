"""Tests for job records, liveness and nnU-Net log parsing."""

import os
import socket
import time
from pathlib import Path

import pytest

from medmcp_nnunet.tools import _jobs
from medmcp_nnunet.tools._paths import NnunetDirs

# A slice of a real nnU-Net 2.8 training log (numpy 2 prints np.float32(...)).
LOG = """2026-10-14 15:13:01.000001: Epoch 0
2026-10-14 15:13:01.000002: Current learning rate: 0.01
2026-10-14 15:13:09.000003: train_loss -0.149
2026-10-14 15:13:09.000004: val_loss -0.6153
2026-10-14 15:13:09.000005: Pseudo dice [np.float32(0.7593), np.float32(0.7275)]
2026-10-14 15:13:09.000006: Epoch time: 7.42 s
2026-10-14 15:13:09.000007: Yayy! New best EMA pseudo Dice: 0.7434
2026-10-14 15:13:10.000001: Epoch 1
2026-10-14 15:13:17.000003: train_loss -0.5
2026-10-14 15:13:17.000004: val_loss -0.7
2026-10-14 15:13:17.000005: Pseudo dice [np.float32(0.81), np.float32(nan)]
2026-10-14 15:13:17.000006: Epoch time: 8.58 s
2026-10-14 15:13:18.000001: Epoch 2
"""


def test_parse_progress(tmp_path: Path) -> None:
    """Completed epochs, last losses, per-class pseudo Dice (nan -> None), timing."""
    (tmp_path / "training_log_2026_10_14_15_13_00.txt").write_text(LOG)
    p = _jobs.parse_progress(tmp_path)
    assert p["epochs_completed"] == 2
    assert p["train_loss"] == -0.5
    assert p["val_loss"] == -0.7
    assert p["pseudo_dice"] == [0.81, None]
    assert p["best_ema_pseudo_dice"] == 0.7434
    assert p["mean_epoch_time_sec"] == 8.0
    assert p["final_validation_dice"] is None


def test_parse_progress_across_resumed_logs(tmp_path: Path) -> None:
    """A resume starts a new log file; progress continues across files by mtime."""
    first = tmp_path / "training_log_2026_10_14_15_13_00.txt"
    first.write_text(LOG)
    second = tmp_path / "training_log_2026_10_9_1_00_00.txt"  # sorts first as a string
    second.write_text(
        "2026-10-14 16:00:00.000001: Epoch 2\n"
        "2026-10-14 16:00:08.000001: Epoch time: 8.00 s\n"
        "2026-10-14 16:01:00.000001: Mean Validation Dice:  0.6789\n"
    )
    os.utime(first, (time.time() - 100, time.time() - 100))
    p = _jobs.parse_progress(tmp_path)
    assert p["epochs_completed"] == 3
    assert p["final_validation_dice"] == 0.6789


def test_parse_progress_empty(tmp_path: Path) -> None:
    """No log yet: zero epochs, no metrics."""
    assert _jobs.parse_progress(tmp_path / "missing")["epochs_completed"] == 0


def _state(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "status": "running",
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "heartbeat_at": time.time(),
    }
    base.update(kw)
    return base


def test_status_live_here() -> None:
    """Our own pid on our own host is running."""
    assert _jobs.effective_status(_state()) == "running"


def test_status_dead_here() -> None:
    """Same host, pid gone: interrupted immediately (no waiting for the heartbeat)."""
    assert _jobs.effective_status(_state(pid=2**22 + 12345)) == "interrupted"


def test_status_other_container() -> None:
    """Another host: a fresh heartbeat means running, a stale one interrupted."""
    assert _jobs.effective_status(_state(hostname="other")) == "running"
    stale = time.time() - _jobs.STALE_AFTER_SEC - 5
    assert _jobs.effective_status(_state(hostname="other", heartbeat_at=stale)) == "interrupted"


@pytest.mark.parametrize("final", ["done", "failed", "stopped"])
def test_status_final(final: str) -> None:
    """Final states are reported as written, whatever the pid."""
    assert _jobs.effective_status(_state(status=final, pid=1, hostname="x")) == final


def test_job_id_and_dir(dirs: NnunetDirs) -> None:
    """Job ids are deterministic and filesystem-safe; traversal is rejected."""
    jid = _jobs.job_id_for("Dataset004_H", "3d_fullres", "all", "nnUNetTrainer", "nnUNetPlans")
    assert jid == "Dataset004_H__3d_fullres__foldall__nnUNetTrainer__nnUNetPlans"
    assert _jobs.job_dir(dirs, jid) == dirs.jobs / jid
    for bad in ("../x", "a/b", "", ".."):
        with pytest.raises(ValueError):
            _jobs.job_dir(dirs, bad)


def test_state_roundtrip_and_active(dirs: NnunetDirs) -> None:
    """write_state/read_state round-trip; active_jobs finds live ones only."""
    live = dirs.jobs / "live"
    dead = dirs.jobs / "dead"
    _jobs.write_state(live, {"job_id": "live", **_state()})
    _jobs.write_state(dead, {"job_id": "dead", **_state(status="done")})
    assert _jobs.read_state(live) is not None
    assert [s["job_id"] for s in _jobs.active_jobs(dirs)] == ["live"]
    _jobs.request_stop(live)
    assert (live / _jobs.STOP_FILE).exists()
    _jobs.clear_stop(live)
    assert not (live / _jobs.STOP_FILE).exists()
