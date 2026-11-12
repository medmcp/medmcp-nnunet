"""Tests for the standalone job entrypoint (nnU-Net itself is mocked)."""

import signal
from typing import Any

import pytest

from medmcp_nnunet import job
from medmcp_nnunet.tools import _jobs, _run_train
from medmcp_nnunet.tools._paths import NnunetDirs
from tests.conftest import make_preprocessed


@pytest.fixture(autouse=True)
def no_process_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the test process's own stdio, process group and SIGTERM handler."""

    def noop(*args: object) -> None:
        return None

    monkeypatch.setattr(job, "_redirect_output", noop)
    monkeypatch.setattr(job.os, "setpgid", noop)
    monkeypatch.setattr(job.signal, "signal", noop)
    for var in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results", "nnUNet_n_proc_DA"):
        monkeypatch.delenv(var, raising=False)


def _args(dirs: NnunetDirs, *extra: str) -> Any:
    return job._parser().parse_args(  # pyright: ignore[reportPrivateUsage]
        [
            "train",
            "--dataset",
            "4",
            "--configuration",
            "2d",
            "--fold",
            "0",
            "--nnunet-dir",
            str(dirs.root),
            *extra,
        ]
    )


def test_job_success_writes_done_state(dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful run ends in 'done' with the validation result and nnU-Net env set."""
    make_preprocessed(dirs)
    seen: dict[str, Any] = {}

    def fake_run(request: dict[str, Any], update: Any) -> dict[str, Any]:
        seen["request"] = request
        seen["env"] = dict(job.os.environ)
        update({"status": "running", "num_epochs": 1, "output_folder": "/x"})
        return {"validation_dice": 0.7}

    monkeypatch.setattr(_run_train, "run", fake_run)
    assert job.train(_args(dirs, "--continue", "--checkpoint-every", "3", "--num-epochs", "9")) == 0
    jid = "Dataset004_Hippocampus__2d__fold0__nnUNetTrainer__nnUNetPlans"
    state = _jobs.read_state(dirs.jobs / jid)
    assert state is not None
    assert state["status"] == "done" and state["exit_code"] == 0
    assert state["validation_dice"] == 0.7
    assert state["request"]["continue_training"] is True
    assert state["request"]["checkpoint_every"] == 3
    assert state["request"]["num_epochs"] == 9
    assert len(state["attempts"]) == 1
    assert seen["env"]["nnUNet_results"] == str(dirs.results)
    assert seen["env"]["nnUNet_compile"] == "f"


def test_job_failure_writes_failed_state(dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception in nnU-Net ends in 'failed' with the error recorded."""
    make_preprocessed(dirs)

    def boom(request: dict[str, Any], update: Any) -> dict[str, Any]:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(_run_train, "run", boom)
    assert job.train(_args(dirs)) == 1
    (state,) = [_jobs.read_state(p) for p in dirs.jobs.iterdir()]
    assert state is not None
    assert state["status"] == "failed"
    assert "CUDA out of memory" in state["error"]


def test_job_refuses_when_already_running(
    dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second job for the same model/fold exits without touching the first."""
    make_preprocessed(dirs)
    jid = "Dataset004_Hippocampus__2d__fold0__nnUNetTrainer__nnUNetPlans"
    _jobs.write_state(
        dirs.jobs / jid,
        {
            "job_id": jid,
            "status": "running",
            "pid": 1,
            "hostname": "elsewhere",
            "heartbeat_at": 9e12,
        },
    )

    def never(*args: object) -> None:
        pytest.fail("must not run")

    monkeypatch.setattr(_run_train, "run", never)
    assert job.train(_args(dirs)) == 2


def test_parser_defaults(dirs: NnunetDirs) -> None:
    """CLI defaults match the tool defaults."""
    a = _args(dirs)
    assert (a.trainer, a.plans, a.device, a.checkpoint_every) == (
        "nnUNetTrainer",
        "nnUNetPlans",
        "auto",
        5,
    )
    assert a.num_workers is None and a.continue_training is False
    assert signal.SIGTERM  # module imported for the handler
