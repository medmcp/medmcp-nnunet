"""The persistent worker (parent and child protocol) with a pure-Python runner."""

import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from medmcp_nnunet.tools._worker import PersistentRunner, WorkerError

ROOT = str(Path(__file__).resolve().parents[1])


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> Iterator[PersistentRunner]:
    """A worker around tests/fake_serve_runner.py, stopped afterwards."""
    monkeypatch.setenv("PYTHONPATH", ROOT)
    r = PersistentRunner("tests.fake_serve_runner")
    yield r
    r.stop()


def test_same_process_across_calls(runner: PersistentRunner) -> None:
    """The second call is served by the same worker process."""
    a = runner.call({"echo": 1})
    b = runner.call({"echo": 2})
    assert a["pid"] == b["pid"] == runner.pid
    assert (a["echo"], b["echo"]) == (1, 2)


def test_runner_error_keeps_worker(runner: PersistentRunner) -> None:
    """An exception in the runner fails the call but not the worker."""
    pid = runner.call({})["pid"]
    with pytest.raises(WorkerError, match="requested failure"):
        runner.call({"fail": True})
    assert runner.call({})["pid"] == pid


def test_crash_reports_exit_code_and_respawns(runner: PersistentRunner) -> None:
    """A dying worker fails the call with its exit code; the next call starts a new one."""
    pid = runner.call({})["pid"]
    with pytest.raises(WorkerError, match="exit code 3"):
        runner.call({"crash": True})
    assert runner.call({})["pid"] != pid


def test_env_change_restarts(runner: PersistentRunner) -> None:
    """A different environment needs a different worker."""
    a = runner.call({}, env={"FAKE_ENV": "a"})
    b = runner.call({}, env={"FAKE_ENV": "b"})
    assert (a["env"], b["env"]) == ("a", "b")
    assert a["pid"] != b["pid"]


def test_one_shot_exits(runner: PersistentRunner) -> None:
    """one_shot: the worker is gone after the call."""
    runner.call({}, one_shot=True)
    assert not runner.alive()


def test_idle_exit_then_transparent_respawn(
    runner: PersistentRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the idle timeout the worker exits; the next call simply starts another."""
    monkeypatch.setenv("MEDMCP_WORKER_IDLE_SEC", "0.5")
    pid = runner.call({})["pid"]
    deadline = time.monotonic() + 10
    while runner.alive() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not runner.alive()
    assert runner.call({})["pid"] != pid


def test_timeout_kills(runner: PersistentRunner) -> None:
    """A call over its timeout kills the worker."""
    with pytest.raises(WorkerError, match="timed out"):
        runner.call({"sleep": 30}, timeout=1)
    assert not runner.alive()


def test_stdout_is_never_touched() -> None:
    """The worker's prints never reach the parent's stdout (the JSON-RPC channel)."""
    code = (
        "from medmcp_nnunet.tools._worker import PersistentRunner\n"
        "r = PersistentRunner('tests.fake_serve_runner')\n"
        "r.call({}); r.call({}); r.stop()\n"
        "print('ONLY-LINE')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={"PYTHONPATH": ROOT, "PATH": "/usr/bin:/bin"},
        check=True,
        timeout=120,
    )
    assert out.stdout == "ONLY-LINE\n"
    assert "noise on stdout" in out.stderr
