"""Tests for the training tools (the job process is replaced by a fake)."""

import os
import socket
import time
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest

from medmcp_nnunet.tools import _jobs, training
from medmcp_nnunet.tools._paths import NnunetDirs
from medmcp_nnunet.tools._run_train import choose_batch_transport, choose_num_workers
from tests.conftest import make_model, make_preprocessed

JOB = "Dataset004_Hippocampus__3d_fullres__fold0__nnUNetTrainer_5epochs__nnUNetPlans"


class FakePopen:
    """Stands in for the detached job: records argv, writes a 'running' state."""

    instances: ClassVar[list["FakePopen"]] = []

    def __init__(self, cmd: list[str], **kw: Any) -> None:
        """Record the launch and write the state a starting job would."""
        self.cmd = cmd
        self.kw = kw
        self.pid = os.getpid()  # alive, on this host
        self.returncode: int | None = None
        FakePopen.instances.append(self)
        nnunet_dir = Path(cmd[cmd.index("--nnunet-dir") + 1])
        jdir = nnunet_dir / "jobs" / JOB
        _jobs.write_state(
            jdir,
            {
                "job_id": JOB,
                "status": "running",
                "pid": self.pid,
                "hostname": socket.gethostname(),
                "heartbeat_at": time.time(),
                "request": {
                    "dataset_name": "Dataset004_Hippocampus",
                    "configuration": "3d_fullres",
                    "fold": "0",
                    "trainer": "nnUNetTrainer_5epochs",
                    "plans": "nnUNetPlans",
                    "device": "auto",
                    "checkpoint_every": 5,
                    "num_workers": None,
                    "pretrained_weights": None,
                },
                "log": str(jdir / "job.log"),
            },
        )

    def poll(self) -> int | None:
        """Still running."""
        return self.returncode


@pytest.fixture
def fake_popen(monkeypatch: pytest.MonkeyPatch) -> type[FakePopen]:
    """Replace the detached launch with FakePopen."""
    FakePopen.instances = []
    monkeypatch.setattr(training.subprocess, "Popen", FakePopen)
    monkeypatch.delenv(training.JOBS_ENV, raising=False)
    monkeypatch.setattr(training, "_LAUNCHED", {})
    return FakePopen


def _start(dirs: NnunetDirs, **kw: Any) -> training.StartTrainingResult:
    args: dict[str, Any] = {
        "dataset": "4",
        "configuration": "3d_fullres",
        "fold": "0",
        "trainer": "nnUNetTrainer_5epochs",
        "nnunet_dir": dirs.root,
    }
    args.update(kw)
    return training.start_training(**args)


def test_start_training_launches_detached_job(
    dirs: NnunetDirs, fake_popen: type[FakePopen]
) -> None:
    """The job entrypoint is spawned detached, logging to the job folder; result is immediate."""
    make_preprocessed(dirs)
    r = _start(dirs, checkpoint_every=2)
    (p,) = fake_popen.instances
    assert p.cmd[1:4] == ["-m", "medmcp_nnunet.job", "train"]
    assert p.cmd[p.cmd.index("--checkpoint-every") + 1] == "2"
    assert "--continue" not in p.cmd
    assert p.kw["start_new_session"] is True
    assert p.kw["stdin"] is training.subprocess.DEVNULL
    assert p.kw["env"]["nnUNet_results"] == str(dirs.results)
    assert r["job_id"] == JOB and r["status"] == "running"
    assert "about two minutes after the last nnU-Net tool call" in r["note"]
    assert "resume_training" in r["_render"]


def test_start_training_hands_the_job_to_a_core_that_runs_jobs(
    dirs: NnunetDirs, fake_popen: type[FakePopen], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With MEDMCP_JOBS=1 nothing is spawned here: the result asks the core for a job."""
    monkeypatch.setenv(training.JOBS_ENV, "1")
    make_preprocessed(dirs)
    r = _start(dirs)
    assert fake_popen.instances == []
    assert r["status"] == "requested"
    assert r.get("medmcp_job") == {"name": JOB}
    assert "keeps running when this chat is idle or closed" in r["note"]
    assert "two minutes" not in r["note"]
    # The assistant must not report a start the core did not confirm.
    assert "started: true" in r["_render"] and "NOT started" in r["_render"]


def test_a_core_job_request_is_refused_like_any_start(
    dirs: NnunetDirs, fake_popen: type[FakePopen], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checks run before the request is made: no job is asked for a refused call."""
    monkeypatch.setenv(training.JOBS_ENV, "1")
    make_preprocessed(dirs)
    make_model(dirs, trainer="nnUNetTrainer_5epochs", configuration="3d_fullres")
    with pytest.raises(FileExistsError, match="resume_training"):
        _start(dirs)


def test_status_says_where_a_job_runs(dirs: NnunetDirs) -> None:
    """A core-run job is reported as a background job, an in-container one as that."""
    for job_id, core_job in (("a", "0123456789ab"), ("b", None)):
        _jobs.write_state(
            dirs.jobs / job_id,
            {
                "job_id": job_id,
                "status": "done",
                "core_job_id": core_job,
                "request": {"dataset_name": "Dataset004_Hippocampus"},
            },
        )
    assert training.training_status("a", nnunet_dir=dirs.root)["runs_in"] == "background job"
    assert training.training_status("b", nnunet_dir=dirs.root)["runs_in"] == "tool container"


def test_start_stops_predict_worker(
    dirs: NnunetDirs, fake_popen: type[FakePopen], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Launching a job first stops the predict worker, which may hold the GPU."""
    order: list[str] = []
    monkeypatch.setattr(training._worker, "stop_predict_worker", lambda: order.append("stop"))  # pyright: ignore[reportPrivateUsage]
    real_init = FakePopen.__init__

    def init(self: FakePopen, cmd: list[str], **kw: Any) -> None:
        order.append("launch")
        real_init(self, cmd, **kw)

    monkeypatch.setattr(FakePopen, "__init__", init)
    make_preprocessed(dirs)
    _start(dirs)
    assert order == ["stop", "launch"]


def test_start_requires_preprocessing(dirs: NnunetDirs, fake_popen: type[FakePopen]) -> None:
    """No plans / no preprocessed configuration: refused with the fix."""
    (dirs.raw / "Dataset004_Hippocampus").mkdir()
    with pytest.raises(FileNotFoundError, match="plan_and_preprocess"):
        _start(dirs)
    make_preprocessed(dirs, configurations=("2d",))
    with pytest.raises(ValueError, match=r"not in nnUNetPlans\.json"):
        _start(dirs)
    assert not fake_popen.instances


def test_start_refuses_existing_checkpoints(dirs: NnunetDirs, fake_popen: type[FakePopen]) -> None:
    """A fold with checkpoints is not silently overwritten."""
    make_preprocessed(dirs)
    make_model(dirs, trainer="nnUNetTrainer_5epochs", folds={"0": ["checkpoint_latest.pth"]})
    with pytest.raises(FileExistsError, match="resume_training"):
        _start(dirs)
    assert _start(dirs, overwrite=True)["status"] == "running"


def test_start_refuses_second_concurrent_job(dirs: NnunetDirs, fake_popen: type[FakePopen]) -> None:
    """Another live job blocks a new one unless allow_concurrent."""
    make_preprocessed(dirs)
    _jobs.write_state(
        dirs.jobs / "other",
        {
            "job_id": "other",
            "status": "running",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
        },
    )
    with pytest.raises(RuntimeError, match="Another training"):
        _start(dirs)
    assert _start(dirs, allow_concurrent=True)["status"] == "running"


def _dead_job(dirs: NnunetDirs) -> Path:
    jdir = dirs.jobs / JOB
    _jobs.write_state(
        jdir,
        {
            "job_id": JOB,
            "status": "running",
            "pid": 999999,
            "hostname": "old-container",
            "heartbeat_at": time.time() - 3600,
            "started_at": time.time() - 4000,
            "num_epochs": 5,
            "request": {
                "dataset_name": "Dataset004_Hippocampus",
                "configuration": "3d_fullres",
                "fold": "0",
                "trainer": "nnUNetTrainer_5epochs",
                "plans": "nnUNetPlans",
                "device": "auto",
                "checkpoint_every": 1,
                "num_workers": None,
                "pretrained_weights": "/x.pth",
            },
            "log": str(jdir / "job.log"),
        },
    )
    (jdir / "job.log").write_text("epoch output\nKilled\n")
    return jdir


def test_status_reports_interrupted_and_resume(
    dirs: NnunetDirs, fake_popen: type[FakePopen]
) -> None:
    """A dead job is 'interrupted' with a log tail; resume relaunches with --continue."""
    make_preprocessed(dirs)
    _dead_job(dirs)
    st = training.training_status(JOB, nnunet_dir=dirs.root)
    assert st["status"] == "interrupted"
    assert "Killed" in st["log_tail"]
    listing = training.training_status(nnunet_dir=dirs.root)
    assert [j["status"] for j in listing["jobs"]] == ["interrupted"]

    r = training.resume_training(JOB, num_workers=2, num_epochs=50, nnunet_dir=dirs.root)
    (p,) = fake_popen.instances
    assert "--continue" in p.cmd
    assert p.cmd[p.cmd.index("--num-workers") + 1] == "2"
    assert p.cmd[p.cmd.index("--num-epochs") + 1] == "50"
    assert "--pretrained-weights" not in p.cmd  # nnU-Net refuses --c with weights
    assert r["continue_training"] is True


def test_resume_refuses_running_job(dirs: NnunetDirs, fake_popen: type[FakePopen]) -> None:
    """Resuming a live job is an error."""
    make_preprocessed(dirs)
    _start(dirs)
    with pytest.raises(RuntimeError, match="still running"):
        training.resume_training(JOB, nnunet_dir=dirs.root)


def test_status_progress_and_eta(dirs: NnunetDirs) -> None:
    """Progress comes from nnU-Net's log in the fold folder; ETA from epoch times."""
    out = (
        dirs.results
        / "Dataset004_Hippocampus"
        / "nnUNetTrainer_5epochs__nnUNetPlans__3d_fullres"
        / "fold_0"
    )
    out.mkdir(parents=True)
    (out / "training_log_2026_10_14_1_2_3.txt").write_text(
        "2026-10-14 01:02:03.000001: Epoch 0\n"
        "2026-10-14 01:02:13.000001: train_loss -0.2\n"
        "2026-10-14 01:02:13.000002: Pseudo dice [np.float32(0.5), np.float32(0.6)]\n"
        "2026-10-14 01:02:13.000003: Epoch time: 10.0 s\n"
    )
    _jobs.write_state(
        dirs.jobs / JOB,
        {
            "job_id": JOB,
            "status": "running",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "num_epochs": 5,
            "output_folder": str(out),
            "started_at": time.time() - 30,
            "request": {
                "dataset_name": "Dataset004_Hippocampus",
                "configuration": "3d_fullres",
                "fold": "0",
            },
        },
    )
    st = training.training_status(JOB, nnunet_dir=dirs.root)
    assert st["status"] == "running"
    assert (st["epoch"], st["num_epochs"]) == (1, 5)
    assert st["pseudo_dice"] == [0.5, 0.6]
    assert st["eta"] == "40s"


def test_stop_training_signals_and_requests(
    dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stop_training drops a stop request and signals a local job's process group."""
    jdir = dirs.jobs / JOB
    _jobs.write_state(
        jdir,
        {"job_id": JOB, "status": "running", "pid": os.getpid(), "hostname": socket.gethostname()},
    )
    killpg = MagicMock()

    def fake_killpg(pid: int, sig: int) -> None:
        killpg(pid, sig)
        state = _jobs.read_state(jdir) or {}
        state["status"] = "stopped"
        _jobs.write_state(jdir, state)

    monkeypatch.setattr(training.os, "killpg", fake_killpg)
    r = training.stop_training(JOB, nnunet_dir=dirs.root)
    assert (jdir / _jobs.STOP_FILE).exists()
    killpg.assert_called_once()
    assert r["status"] == "stopped"


def test_stop_unknown_job(dirs: NnunetDirs) -> None:
    """Stopping a job that does not exist fails clearly."""
    with pytest.raises(FileNotFoundError):
        training.stop_training("nope", nnunet_dir=dirs.root)


@pytest.mark.parametrize(
    ("batch_mib", "shm_mib", "expected"),
    [
        (1, 64, 12),  # small batches: every worker fits
        (7, 64, 0),  # 3d batches near docker's default: single-threaded
        (7, 2048, 12),  # with a real --shm-size
        (4, 64, 12),
        (6, 64, 0),
    ],
)
def test_choose_num_workers(batch_mib: int, shm_mib: int, expected: int) -> None:
    """Augmentation workers are sized against /dev/shm."""
    n, note = choose_num_workers(batch_mib * 2**20, 12, shm_mib * 2**20)
    assert n == expected
    assert ("single-threaded" in note) == (expected == 0)


@pytest.mark.parametrize(
    ("shm_mib", "start", "expected"),
    [
        (16384, "fork", (12, "shm")),  # the queues fit: torch's shared memory
        (64, "fork", (12, "pipe")),  # docker default: all workers, batches via pipes
        (64, "spawn", (0, "shm")),  # no fork, no inherited reducer: shrink as before
        (None, "fork", (12, "shm")),  # unknown size: nnU-Net's default
    ],
)
def test_choose_batch_transport(shm_mib: int | None, start: str, expected: tuple[int, str]) -> None:
    """Too little /dev/shm means pipes, not fewer workers, when workers are forked."""
    shm = None if shm_mib is None else shm_mib * 2**20
    n, transport, note = choose_batch_transport(25 * 2**20, 12, shm, start)
    assert (n, transport) == expected
    assert ("pipes" in note) == (transport == "pipe")
    assert choose_batch_transport(25 * 2**20, 0, shm, start)[:2] == (0, "none")


def test_num_epochs_is_passed_and_replayed(dirs: NnunetDirs, fake_popen: type[FakePopen]) -> None:
    """num_epochs reaches the job; resume keeps it unless overridden."""
    make_preprocessed(dirs)
    _start(dirs, num_epochs=7)
    first = fake_popen.instances[-1].cmd
    assert first[first.index("--num-epochs") + 1] == "7"
    with pytest.raises(ValueError, match="num_epochs"):
        _start(dirs, num_epochs=0, overwrite=True)
