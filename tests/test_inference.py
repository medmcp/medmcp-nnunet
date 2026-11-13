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


def test_predict_reports_channel_assignment_and_name_mismatch(
    dirs: NnunetDirs, tmp_path: Path
) -> None:
    """The result says which file went in as which channel, and flags a swap."""
    make_model(dirs, channels=["T1", "FLAIR"])
    t1, fl = _inputs(tmp_path, ["s1_T1.nii.gz", "s1_FLAIR.nii.gz"])
    with patch(_RUNNER, side_effect=_fake_runner([])):
        ok = predict([[t1, fl]], dataset=4, nnunet_dir=dirs.root)
        swapped = predict([[fl, t1]], dataset="4", nnunet_dir=dirs.root)
    assert ok["channel_assignment"] == [{"T1": t1, "FLAIR": fl}]
    assert ok["warnings"] == []
    assert len(swapped["warnings"]) == 2 and "suggests 'FLAIR'" in swapped["warnings"][0]
    assert "confirm the inputs" in swapped["_render"]


def test_predict_names_say_nothing_no_warning(dirs: NnunetDirs, tmp_path: Path) -> None:
    """File names without any channel name produce no warning."""
    make_model(dirs, channels=["T1", "FLAIR"])
    a, b = _inputs(tmp_path, ["scan_a.nii.gz", "scan_b.nii.gz"])
    with patch(_RUNNER, side_effect=_fake_runner([])):
        assert predict([[a, b]], dataset="4", nnunet_dir=dirs.root)["warnings"] == []


def test_predict_points_to_the_checkpoint_that_exists(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A model shared with only checkpoint_best says how to predict with it."""
    mdir = make_model(dirs, folds={"0": ["checkpoint_best.pth"]})
    (img,) = _inputs(tmp_path, ["a.nii.gz"])
    with pytest.raises(FileNotFoundError, match=r"pass checkpoint='checkpoint_best\.pth'"):
        predict([img], model_dir=mdir)


def test_predict_reports_trainer_fallback(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A model whose trainer class is not installed predicts, with a warning."""
    make_model(dirs)
    (img,) = _inputs(tmp_path, ["a.nii.gz"])

    def fake(request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        return {**_fake_runner([])(request), "trainer_fallback": "MyTrainer"}

    with patch(_RUNNER, side_effect=fake):
        r = predict([img], dataset="4", nnunet_dir=dirs.root)
    assert any("'MyTrainer' is not installed" in w for w in r["warnings"])


def test_unknown_trainer_falls_back_to_base_trainer(monkeypatch: pytest.MonkeyPatch) -> None:
    """nnU-Net's trainer lookup returns the base trainer for a class it cannot find."""
    import nnunetv2.inference.predict_from_raw_data as upstream
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    from medmcp_nnunet.tools import _run_predict

    monkeypatch.setattr(
        upstream,
        "recursive_find_trainer_class_by_name",
        upstream.recursive_find_trainer_class_by_name,
    )
    monkeypatch.setattr(_run_predict, "_FALLBACKS", [])
    _run_predict._find_unknown_trainers()  # pyright: ignore[reportPrivateUsage]
    lookup = upstream.recursive_find_trainer_class_by_name
    assert lookup("TrainerNobodyHasInstalled") is nnUNetTrainer
    assert _run_predict._FALLBACKS == ["TrainerNobodyHasInstalled"]  # pyright: ignore[reportPrivateUsage]
    assert lookup("nnUNetTrainer_5epochs").__name__ == "nnUNetTrainer_5epochs"
