"""A runner child that outlives one tool call (parent side of ``_proc.serve_main``).

A ``predict`` child spends seconds before its first voxel: importing torch and
nnU-Net, initializing CUDA, loading checkpoints, autotuning cuDNN. The persistent
worker pays that once and keeps the last model loaded, so repeated calls on the
same model start predicting at once. It exits by itself after
``MEDMCP_WORKER_IDLE_SEC`` (default 600) without a request, and the training tools
stop it before launching a job, so it never holds GPU memory a training needs.

FastMCP runs synchronous tools on its event loop, so calls never overlap and
nothing drains a pipe between them: the worker's stdout and stderr therefore go to
a log file (relayed to our stderr after each call, like ``run_runner`` does), and
only the small protocol lines travel over a pipe.
"""

import atexit
import contextlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from medmcp_nnunet.tools._proc import JsonDict, child_env, read_tail, tail

# Seconds to wait for the worker to confirm it read a request. Only an idle exit
# racing the request can make it miss one, and then the response pipe closes at once.
_ACK_TIMEOUT = 60.0


class WorkerError(RuntimeError):
    """The worker failed or died while handling a request."""


class PersistentRunner:
    """One long-lived ``python -m <module> --serve`` child, respawned as needed."""

    def __init__(self, module: str) -> None:
        """Nothing starts until the first :meth:`call`."""
        self.module = module
        self._proc: subprocess.Popen[bytes] | None = None
        self._resp: int | None = None
        self._buf = b""
        self._env_key: tuple[tuple[str, str], ...] | None = None
        self._log: Path | None = None
        self._log_pos = 0
        atexit.register(self.stop)

    @property
    def pid(self) -> int | None:
        """PID of the running worker, if any."""
        proc = self._proc
        return proc.pid if proc is not None and proc.poll() is None else None

    def alive(self) -> bool:
        """Whether a worker process is running."""
        return self._proc is not None and self._proc.poll() is None

    def call(
        self,
        request: JsonDict,
        *,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        one_shot: bool = False,
    ) -> JsonDict:
        """Send ``request`` to the worker (starting it if needed) and return its result.

        Args:
            request: JSON-serialisable request for the runner's function.
            env: Extra environment for the worker; a different value restarts it.
            timeout: Seconds before the worker is killed and the call fails.
            one_shot: Let the worker exit after this request (frees its memory).

        Raises:
            WorkerError: the runner raised, the worker died, or it timed out.
        """
        key = tuple(sorted((env or {}).items()))
        line = (json.dumps({"request": request, "one_shot": one_shot}) + "\n").encode()
        for attempt in range(2):
            if not self.alive() or self._env_key != key:
                self.stop()
                self._spawn(env, key)
            try:
                self._send(line)
                self._read_line(time.monotonic() + _ACK_TIMEOUT)
                break
            except (BrokenPipeError, EOFError, TimeoutError):
                pass
            # The worker exited (idle timeout) just as the request arrived: retry once.
            self.stop(kill=True)
            if attempt == 1:
                raise WorkerError(f"{self.module} worker exited before reading the request")
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            raw = self._read_line(deadline)
        except TimeoutError as exc:
            self.stop(kill=True)
            raise WorkerError(f"{self.module} timed out after {timeout:.0f}s") from exc
        except EOFError as exc:
            code = self._wait_exit()
            hint = " (SIGKILL: likely out of memory)" if code == -signal.SIGKILL else ""
            out = self._relay()
            self.stop()
            raise WorkerError(
                f"{self.module} worker died with exit code {code}{hint}\n"
                f"--- output tail ---\n{tail(out, 2000)}"
            ) from exc
        out = self._relay()
        result = cast("JsonDict", json.loads(raw))
        if one_shot:
            self.stop()
        if not result.pop("ok", False):
            raise WorkerError(f"{result.get('error')}\n--- output tail ---\n{tail(out, 2000)}")
        return result

    def stop(self, kill: bool = False) -> None:
        """End the worker: EOF on its stdin, then SIGKILL if it does not exit in 10 s."""
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.stdin is not None:
                with contextlib.suppress(BrokenPipeError):
                    proc.stdin.close()
            if kill or not _wait(proc, 10.0):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if self._resp is not None:
            os.close(self._resp)
            self._resp = None
        self._buf = b""
        if self._log is not None:
            shutil.rmtree(self._log.parent, ignore_errors=True)
            self._log = None

    # -- internals ------------------------------------------------------------------

    def _spawn(self, env: Mapping[str, str] | None, key: tuple[tuple[str, str], ...]) -> None:
        resp_r, resp_w = os.pipe()
        log_dir = Path(tempfile.mkdtemp(prefix="medmcp-nnunet-worker-"))
        self._log = log_dir / "worker.log"
        self._log_pos = 0
        with self._log.open("wb") as log:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", self.module, "--serve", str(resp_w)],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=child_env(env),
                pass_fds=(resp_w,),
                start_new_session=True,
            )
        os.close(resp_w)
        self._resp = resp_r
        self._env_key = key

    def _send(self, line: bytes) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(line)
        self._proc.stdin.flush()

    def _read_line(self, deadline: float | None) -> bytes:
        assert self._resp is not None
        while b"\n" not in self._buf:
            wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([self._resp], [], [], wait)
            if not ready:
                raise TimeoutError
            chunk = os.read(self._resp, 1 << 16)
            if not chunk:
                raise EOFError
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line

    def _wait_exit(self) -> int | None:
        proc = self._proc
        if proc is None:
            return None
        _wait(proc, 10.0)
        return proc.returncode

    def _relay(self) -> str:
        """Copy the worker's new log output to our stderr; return it."""
        if self._log is None:
            return ""
        try:
            with self._log.open("rb") as f:
                f.seek(self._log_pos)
                new = f.read()
        except OSError:
            return read_tail(self._log)
        self._log_pos += len(new)
        text = new.decode("utf-8", errors="replace")
        if text:
            sys.stderr.write(text)
            sys.stderr.flush()
        return text


def _wait(proc: subprocess.Popen[bytes], timeout: float) -> bool:
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return True


predict_worker = PersistentRunner("medmcp_nnunet.tools._run_predict")


def stop_predict_worker() -> None:
    """Stop the predict worker (and free its GPU memory) if it is running."""
    predict_worker.stop()
