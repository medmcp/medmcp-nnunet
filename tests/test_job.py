"""Tests for the standalone job entrypoint (nnU-Net itself is mocked)."""

import json
import re
import signal
from pathlib import Path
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


def test_call_runs_an_approved_start_training_call(
    dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``call start_training '<json>'`` validates like the tool, then trains."""
    make_preprocessed(dirs)
    seen: dict[str, Any] = {}

    def fake_train(args: Any) -> int:
        seen["args"] = args
        return 0

    monkeypatch.setattr(job, "train", fake_train)
    # As the model sent them: an integer dataset, the folder as a string.
    arguments = json.dumps(
        {"dataset": 4, "configuration": "2d", "num_epochs": 3, "nnunet_dir": str(dirs.root)}
    )
    assert job.call("start_training", arguments) == 0
    args = seen["args"]
    assert (args.dataset, args.configuration, args.fold) == ("Dataset004_Hippocampus", "2d", "0")
    assert args.num_epochs == 3 and args.continue_training is False
    assert args.nnunet_dir == str(dirs.root)


def test_call_refuses_what_the_tool_refuses(
    dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bad JSON, unknown arguments and a failed check end the job without training."""

    def never(args: Any) -> int:
        raise AssertionError("train must not run")

    monkeypatch.setattr(job, "train", never)
    assert job.call("start_training", "not json") == 2
    assert job.call("start_training", "[1]") == 2
    # Not preprocessed: the tool's own message.
    (dirs.raw / "Dataset004_Hippocampus").mkdir(parents=True)
    arguments = json.dumps({"dataset": "4", "nnunet_dir": str(dirs.root)})
    assert job.call("start_training", arguments) == 1
    assert "plan_and_preprocess" in capsys.readouterr().err
    assert job.call("start_training", json.dumps({"dataset": "4", "command": "rm -rf"})) == 1
    assert job.call("resume_training", json.dumps({"job_id": "nope", "nnunet_dir": "/x"})) == 1


def test_call_resumes_with_continue(dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch) -> None:
    """``call resume_training`` rebuilds the recorded request and continues it."""
    make_preprocessed(dirs)
    jid = "Dataset004_Hippocampus__2d__fold0__nnUNetTrainer__nnUNetPlans"
    _jobs.write_state(
        dirs.jobs / jid,
        {
            "job_id": jid,
            "status": "stopped",
            "request": {
                "dataset_name": "Dataset004_Hippocampus",
                "configuration": "2d",
                "fold": "0",
                "trainer": "nnUNetTrainer",
                "plans": "nnUNetPlans",
                "device": "auto",
                "checkpoint_every": 5,
            },
        },
    )
    seen: dict[str, Any] = {}

    def fake_train(args: Any) -> int:
        seen["args"] = args
        return 0

    monkeypatch.setattr(job, "train", fake_train)
    arguments = json.dumps({"job_id": jid, "num_epochs": 7, "nnunet_dir": str(dirs.root)})
    assert job.call("resume_training", arguments) == 0
    assert seen["args"].continue_training is True and seen["args"].num_epochs == 7


def test_the_image_label_declares_the_job_runner_this_entrypoint_implements() -> None:
    """The Dockerfile's label and the ``call`` subcommand name the same tools."""
    dockerfile = (Path(__file__).parents[1] / "Dockerfile").read_text()
    match = re.search(r"^LABEL org\.medmcp\.stack='(.*)'$", dockerfile, re.M)
    assert match is not None
    declared = json.loads(match.group(1))["job"]
    assert declared["command"] == ["medmcp-nnunet-job", "call"]
    assert set(declared["tools"]) == job.JOB_TOOLS


def test_a_core_job_records_its_id_in_the_state(
    dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status can tell a core-run job from an in-container one."""
    make_preprocessed(dirs)
    monkeypatch.setenv("MEDMCP_JOB_ID", "0123456789ab")

    def fake_run(request: dict[str, Any], update: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(_run_train, "run", fake_run)
    assert job.train(_args(dirs)) == 0
    jid = "Dataset004_Hippocampus__2d__fold0__nnUNetTrainer__nnUNetPlans"
    state = _jobs.read_state(dirs.jobs / jid)
    assert state is not None and state["core_job_id"] == "0123456789ab"


def test_core_progress_from_the_training_log(tmp_path: Path) -> None:
    """Epoch, best pseudo-Dice and time left, as the core's jobs list shows them."""
    from medmcp_nnunet.job import core_progress

    fold = tmp_path / "fold_0"
    fold.mkdir()
    (fold / "training_log_2026_1_1_00_00_00.txt").write_text(
        "2026-01-01 00:00:00.000000: Epoch 0\n"
        "2026-01-01 00:01:00.000000: Epoch time: 60.0 s\n"
        "2026-01-01 00:01:00.000000: Yayy! New best EMA pseudo Dice: 0.8123\n"
        "2026-01-01 00:01:00.000000: Epoch 1\n"
        "2026-01-01 00:02:00.000000: Epoch time: 60.0 s\n"
    )
    got = core_progress({"output_folder": str(fold), "num_epochs": 10})
    assert got == {"text": "epoch 2/10 · pseudo-Dice 0.81 · ~8 min left", "fraction": 0.2}
    assert core_progress({"num_epochs": 10}) is None
