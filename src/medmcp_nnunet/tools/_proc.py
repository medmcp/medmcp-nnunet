"""Run nnU-Net work in a child process, never in the MCP server process.

The MCP server speaks JSON-RPC over stdout, and nnU-Net prints to stdout freely
(banners, progress bars, per-epoch logs; its multiprocessing workers too). Every
tool that touches nnU-Net, torch, or an imaging library therefore runs a
``python -m medmcp_nnunet.tools._run_*`` child: the request goes in as a JSON file,
the result comes back as a JSON file, and the child's stdout/stderr go to a log
file or a pipe -- never to the server's stdout. This also keeps start-up fast (the
server never imports torch) and confines a crash or OOM to one call.

The child side lives in :func:`runner_main`, shared by every runner module. A runner
that is expensive to start (``predict``: torch, CUDA, the model) can also run as a
persistent worker through :func:`serve_main`; the parent side of that is
:mod:`medmcp_nnunet.tools._worker`.
"""

import contextlib
import importlib.util
import json
import os
import select
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping, MutableMapping
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any, cast

JsonDict = dict[str, Any]

# How much of a failed child's output to quote back in the error.
_TAIL_CHARS = 4000

SMAUGLAB_TRAINER = "nnUNetTrainerDAExtGPU"
# Folder of trainer shims for nnU-Net's nnUNet_extTrainer lookup.
_EXT_TRAINERS = Path(__file__).resolve().parents[1] / "_ext_trainers"


def smauglab_spec() -> ModuleSpec | None:
    """Import spec of the optional SmaugLab package, if installed (does not import it)."""
    return importlib.util.find_spec("smauglab")


def with_ext_trainers(env: MutableMapping[str, str]) -> MutableMapping[str, str]:
    """Add the SmaugLab trainer shim to ``nnUNet_extTrainer`` when SmaugLab is installed."""
    if smauglab_spec() is not None:
        paths = [p for p in env.get("nnUNet_extTrainer", "").split(os.pathsep) if p]
        if str(_EXT_TRAINERS) not in paths:
            paths.append(str(_EXT_TRAINERS))
        env["nnUNet_extTrainer"] = os.pathsep.join(paths)
    return env


def child_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for an nnU-Net child process.

    ``nnUNet_compile`` defaults to off: nnU-Net enables ``torch.compile`` by default
    on CUDA, which needs triton (no aarch64 wheel; the lock excludes it there) and a
    C compiler (not in the image). Set it explicitly to opt back in. With SmaugLab
    installed, its trainer is made findable (:func:`with_ext_trainers`).
    """
    env = dict(os.environ)
    env.setdefault("nnUNet_compile", "f")
    env.setdefault("MPLBACKEND", "Agg")
    env["PYTHONUNBUFFERED"] = "1"
    if extra:
        env.update(extra)
    with_ext_trainers(env)
    return env


def tail(text: str, limit: int = _TAIL_CHARS) -> str:
    """Return the last ``limit`` characters of ``text``."""
    return text if len(text) <= limit else "..." + text[-limit:]


def read_tail(path: Path, limit: int = _TAIL_CHARS) -> str:
    """Return the last ``limit`` characters of a (log) file, or '' if unreadable."""
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def run_runner(
    module: str,
    request: JsonDict,
    *,
    env: Mapping[str, str] | None = None,
    log_path: Path | None = None,
    timeout: float | None = None,
) -> JsonDict:
    """Run ``python -m <module> <request.json> <result.json>`` and return its result.

    Args:
        module: Runner module, e.g. ``medmcp_nnunet.tools._run_predict``.
        request: JSON-serialisable request handed to the runner.
        env: Extra environment variables (merged over :func:`child_env`).
        log_path: When given, the child's stdout+stderr are written there (for long,
            chatty runs); otherwise they are captured and relayed to our stderr.
        timeout: Seconds before the child is killed.

    Returns:
        The runner's result dict (its ``ok`` key removed).

    Raises:
        RuntimeError: the child failed; the message carries its error and output tail.
    """
    import subprocess

    with tempfile.TemporaryDirectory(prefix="medmcp-nnunet-") as tmp:
        req_path = Path(tmp) / "request.json"
        res_path = Path(tmp) / "result.json"
        req_path.write_text(json.dumps(request))
        cmd = [sys.executable, "-m", module, str(req_path), str(res_path)]
        output = ""
        try:
            if log_path is not None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("ab") as log:
                    proc = subprocess.run(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=child_env(env),
                        timeout=timeout,
                        check=False,
                    )
                output = read_tail(log_path)
            else:
                proc = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    env=child_env(env),
                    timeout=timeout,
                    check=False,
                )
                output = (proc.stdout or "") + (proc.stderr or "")
                if output:
                    sys.stderr.write(output)
                    sys.stderr.flush()
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{module} timed out after {timeout:.0f}s") from exc

        result: JsonDict = {}
        if res_path.exists():
            with contextlib.suppress(json.JSONDecodeError):
                result = cast("JsonDict", json.loads(res_path.read_text()))

    if proc.returncode != 0 or not result.get("ok"):
        error = result.get("error") or f"exit code {proc.returncode}"
        where = f" (full log: {log_path})" if log_path is not None else ""
        raise RuntimeError(f"{error}{where}\n--- output tail ---\n{tail(output, 2000)}")
    result.pop("ok", None)
    return result


def runner_main(fn: Callable[[JsonDict], JsonDict]) -> None:
    """Entry point shared by the ``_run_*`` modules (child side of :func:`run_runner`).

    Reads the request file named in ``argv[1]``, calls ``fn(request)`` with Python
    and C-level stdout both redirected to stderr, and writes ``{"ok": true, ...}``
    or ``{"ok": false, "error": ...}`` to ``argv[2]``. Exits non-zero on failure.
    """
    if len(sys.argv) != 3:
        print("usage: python -m <runner> <request.json> <result.json>", file=sys.stderr)
        raise SystemExit(2)
    req_path, res_path = Path(sys.argv[1]), Path(sys.argv[2])
    request = cast("JsonDict", json.loads(req_path.read_text()))

    # Belt and braces: the parent never hands us its stdout, but route fd 1 to
    # stderr anyway so nothing a library prints can land anywhere surprising.
    sys.stdout.flush()
    os.dup2(2, 1)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = fn(request)
        payload: JsonDict = {"ok": True, **result}
        code = 0
    except Exception as exc:
        traceback.print_exc()
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        code = 1
    res_path.write_text(json.dumps(payload))
    sys.stderr.flush()
    # os._exit: skip interpreter teardown, where nnU-Net's leftover worker pools
    # and CUDA contexts occasionally hang a child that has already finished.
    os._exit(code)


IDLE_ENV = "MEDMCP_WORKER_IDLE_SEC"
DEFAULT_IDLE_SEC = 600.0


def serve_main(fn: Callable[[JsonDict], JsonDict]) -> None:
    """Persistent-worker entry point: ``python -m <runner> --serve <response fd>``.

    Reads one JSON line ``{"request": ..., "one_shot": bool}`` at a time from stdin,
    answers ``{"ack": true}`` as soon as it has it, then ``{"ok": true, ...}`` or
    ``{"ok": false, "error": ...}`` on the response fd (stdout, like in
    :func:`runner_main`, goes to stderr, i.e. the worker's log). Exits on EOF, after
    a ``one_shot`` request, or after ``MEDMCP_WORKER_IDLE_SEC`` (default 600) without
    a request, which frees whatever the worker holds (GPU memory).

    One request is in flight at a time (the parent waits for the answer), so a
    line-buffered stdin cannot hold a second request that ``select`` would miss.
    """
    resp = os.fdopen(int(sys.argv[2]), "w", buffering=1)
    sys.stdout.flush()
    os.dup2(2, 1)
    idle = float(os.environ.get(IDLE_ENV, DEFAULT_IDLE_SEC))
    stdin = sys.stdin.buffer
    while True:
        ready, _, _ = select.select([stdin], [], [], idle)
        if not ready:
            break
        line = stdin.readline()
        if not line:
            break
        msg = cast("JsonDict", json.loads(line))
        resp.write('{"ack": true}\n')
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = fn(cast("JsonDict", msg["request"]))
            payload: JsonDict = {"ok": True, **result}
        except Exception as exc:
            traceback.print_exc()
            payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stderr.flush()
        resp.write(json.dumps(payload) + "\n")
        if msg.get("one_shot"):
            break
    resp.close()
    sys.stderr.flush()
    os._exit(0)
