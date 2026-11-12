"""A pure-Python runner for the persistent-worker tests (no torch)."""

import os
import sys
import time
from typing import Any

from medmcp_nnunet.tools._proc import runner_main, serve_main


def _handle(req: dict[str, Any]) -> dict[str, Any]:
    print("noise on stdout that must stay out of the protocol")
    if req.get("crash"):
        os._exit(3)
    if req.get("sleep"):
        time.sleep(float(req["sleep"]))
    if req.get("fail"):
        raise ValueError("requested failure")
    return {"pid": os.getpid(), "echo": req.get("echo"), "env": os.environ.get("FAKE_ENV")}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve_main(_handle)
    else:
        runner_main(_handle)
