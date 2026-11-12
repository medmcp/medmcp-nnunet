"""Tests for predict (the inference worker is mocked)."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from medmcp_nnunet.tools._paths import NnunetDirs
from medmcp_nnunet.tools.inference import predict
from tests.conftest import make_model

_RUNNER = "medmcp_nnunet.tools._worker.predict_worker.call"


def _fake_runner(calls: list[dict[str, Any]]):
    def fake(request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        calls.append({**request, "_kw": kw})
        outs: list[str] = []
        for o in request["outputs"]:
            Path(o + ".nii.gz").write_bytes(b"x")
            outs.append(o + ".nii.gz")
        return {"outputs": outs, "device": "cuda", "predict_sec": 1.5}

    return fake


def _inputs(tmp_path: Path, names: list[str]) -> list[str]:
    paths: list[str] = []
    for n in names:
        p = tmp_path / n
        p.write_bytes(b"img")
        paths.append(str(p))
    return paths


def test_predict_two_channel_model(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Channels are passed per case in order; outputs are named after the input."""
    make_model(
        dirs,
        channels=["T1", "FLAIR"],
        folds={"0": ["checkpoint_final.pth"], "1": ["checkpoint_final.pth"]},
    )
    t1, fl = _inputs(tmp_path, ["s1_T1.nii.gz", "s1_FLAIR.nii.gz"])
    calls: list[dict[str, Any]] = []
    with patch(_RUNNER, side_effect=_fake_runner(calls)):
        r = predict([[t1, fl]], dataset="4", nnunet_dir=dirs.root)
    (req,) = calls
    assert req["cases"] == [[t1, fl]]
    assert req["folds"] == ["0", "1"]
    assert r["outputs"] == [str(tmp_path / "s1_T1_Dataset004_Hippocampus_seg.nii.gz")]
    assert r["device"] == "cuda"
    assert r["labels"]["posterior"] == 2


def test_predict_wrong_channel_count(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A case with the wrong number of channels names the expected ones."""
    make_model(dirs, channels=["T1", "FLAIR"])
    (t1,) = _inputs(tmp_path, ["s1_T1.nii.gz"])
    with pytest.raises(ValueError, match=r"\['T1', 'FLAIR'\]"):
        predict([t1], dataset="4", nnunet_dir=dirs.root)


def test_predict_checkpoint_selection(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Default folds are those holding the requested checkpoint."""
    mdir = make_model(dirs, folds={"0": ["checkpoint_best.pth"], "1": ["checkpoint_final.pth"]})
    (img,) = _inputs(tmp_path, ["a.nii.gz"])
    calls: list[dict[str, Any]] = []
    with patch(_RUNNER, side_effect=_fake_runner(calls)):
        predict([img], model_dir=mdir, checkpoint="checkpoint_best.pth", output_dir=tmp_path / "o")
    assert calls[0]["folds"] == ["0"]
    assert calls[0]["checkpoint"] == "checkpoint_best.pth"
    with pytest.raises(FileNotFoundError, match="no checkpoint_final"):
        predict([img], model_dir=mdir, folds=["0"])


def test_predict_missing_model_or_input(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Missing model or input files fail clearly."""
    make_model(dirs)
    with pytest.raises(FileNotFoundError, match="No trained model"):
        predict([str(tmp_path / "a.nii.gz")], dataset="4", configuration="2d", nnunet_dir=dirs.root)
    with pytest.raises(FileNotFoundError, match="Input not found"):
        predict([str(tmp_path / "missing.nii.gz")], dataset="4", nnunet_dir=dirs.root)


def test_predict_refuses_cascade(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Cascade models are refused with a pointer to the alternatives."""
    mdir = make_model(dirs, configuration="3d_cascade_fullres")
    (img,) = _inputs(tmp_path, ["a.nii.gz"])
    with pytest.raises(ValueError, match="Cascade"):
        predict([img], model_dir=mdir)


def test_predict_worker_exits_after_call_while_training(dirs: NnunetDirs, tmp_path: Path) -> None:
    """With a training job running, the worker is told not to keep the GPU."""
    import os
    import socket
    import time

    from medmcp_nnunet.tools import _jobs

    mdir = make_model(dirs)
    (img,) = _inputs(tmp_path, ["a.nii.gz"])
    calls: list[dict[str, Any]] = []
    with patch(_RUNNER, side_effect=_fake_runner(calls)):
        predict([img], model_dir=mdir, output_dir=tmp_path / "o", nnunet_dir=dirs.root)
        _jobs.write_state(
            _jobs.job_dir(dirs, "somejob"),
            {
                "job_id": "somejob",
                "status": "running",
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "heartbeat_at": time.time(),
            },
        )
        predict([img], model_dir=mdir, output_dir=tmp_path / "o", nnunet_dir=dirs.root)
    assert [c["_kw"]["one_shot"] for c in calls] == [False, True]
