"""Tests for list_models, export_model and install_model."""

import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from medmcp_nnunet.tools._paths import NnunetDirs
from medmcp_nnunet.tools.models import export_model, install_model, list_models
from tests.conftest import make_model, make_preprocessed


def test_list_models_reports_folds_and_datasets(dirs: NnunetDirs) -> None:
    """Models list trainer/plans/config, folds with checkpoints and Dice; datasets too."""
    make_preprocessed(dirs)
    make_model(
        dirs,
        folds={
            "0": ["checkpoint_final.pth", "checkpoint_best.pth"],
            "1": ["checkpoint_latest.pth"],
        },
    )
    r = list_models(nnunet_dir=dirs.root)
    (m,) = r["models"]
    assert (m["dataset"], m["trainer"], m["plans"], m["configuration"]) == (
        "Dataset004_Hippocampus",
        "nnUNetTrainer",
        "nnUNetPlans",
        "3d_fullres",
    )
    assert m["channel_names"] == ["MRI"]
    f0, f1 = m["folds"]
    assert f0 == {
        "fold": "0",
        "checkpoints": ["checkpoint_final.pth", "checkpoint_best.pth"],
        "validation_dice": 0.8123,
        "complete": True,
    }
    assert f1["complete"] is False and f1["validation_dice"] is None
    (d,) = r["datasets"]
    assert d["preprocessed"] == {"nnUNetPlans": ["2d", "3d_fullres"]}


def test_list_models_empty(dirs: NnunetDirs) -> None:
    """An empty tree lists nothing (and does not fail)."""
    r = list_models(nnunet_dir=dirs.root)
    assert r["models"] == [] and r["datasets"] == []


def test_export_calls_nnunet_exporter(dirs: NnunetDirs) -> None:
    """export_model passes the finished folds to nnU-Net's exporter."""
    make_model(dirs, folds={"0": ["checkpoint_final.pth"], "1": ["checkpoint_latest.pth"]})
    seen: dict[str, Any] = {}

    def fake(module: str, request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        seen.update(request)
        Path(request["output_file"]).write_bytes(b"PK")
        return {}

    with patch("medmcp_nnunet.tools.models.run_runner", side_effect=fake):
        r = export_model(dataset="4", nnunet_dir=dirs.root)
    assert seen["folds"] == ["0"]
    assert seen["configurations"] == ["3d_fullres"]
    assert seen["checkpoints"] == ["checkpoint_final.pth"]
    assert Path(r["zip_path"]).parent == dirs.exports


def test_export_refuses_unfinished_fold(dirs: NnunetDirs) -> None:
    """Explicitly requesting an unfinished fold fails before calling nnU-Net."""
    make_model(dirs, folds={"0": ["checkpoint_final.pth"], "1": ["checkpoint_best.pth"]})
    with pytest.raises(FileNotFoundError, match="not finished"):
        export_model(dataset="4", folds=["1"], nnunet_dir=dirs.root)


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


MODEL = "Dataset004_Hippocampus/nnUNetTrainer__nnUNetPlans__2d"


def test_install_model(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A well-formed export zip installs into results and is described."""
    zp = _zip(
        tmp_path / "m.zip",
        {
            f"{MODEL}/plans.json": b'{"configurations": {}}',
            f"{MODEL}/dataset.json": (
                b'{"channel_names": {"0": "MRI"}, "labels": {"background": 0}}'
            ),
            f"{MODEL}/fold_0/checkpoint_final.pth": b"x",
        },
    )
    r = install_model(zp, nnunet_dir=dirs.root)
    (m,) = r["installed"]
    assert m["configuration"] == "2d" and m["folds"][0]["complete"]
    assert (dirs.results / MODEL / "fold_0" / "checkpoint_final.pth").is_file()
    with pytest.raises(FileExistsError):
        install_model(zp, nnunet_dir=dirs.root)
    assert install_model(zp, overwrite=True, nnunet_dir=dirs.root)["installed"]


@pytest.mark.parametrize(
    "members",
    [
        {"../evil.pth": b"x"},
        {"/abs/Dataset001_X/a__b__c/fold_0/x.pth": b"x"},
        {"random/file.pth": b"x"},
        {f"{MODEL}/plans.json": b"{}"},  # no checkpoint
    ],
)
def test_install_rejects_bad_zips(
    dirs: NnunetDirs, tmp_path: Path, members: dict[str, bytes]
) -> None:
    """Unsafe paths and non-nnU-Net archives are refused before extraction."""
    zp = _zip(tmp_path / "bad.zip", members)
    with pytest.raises(ValueError):
        install_model(zp, nnunet_dir=dirs.root)
    assert not any(dirs.results.iterdir())
