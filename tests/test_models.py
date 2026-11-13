"""Tests for list_models, export_model and install_model."""

import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from medmcp_nnunet.tools._paths import NnunetDirs
from medmcp_nnunet.tools.models import (
    describe_model,
    export_model,
    install_model,
    list_models,
)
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


# ── models from elsewhere: the layouts people actually share ─────────────────────

_PLANS = (
    b'{"dataset_name": "Dataset004_Hippocampus", "plans_name": "nnUNetPlans", '
    b'"transpose_forward": [0, 1, 2], "configurations": {"3d_fullres": {"spacing": '
    b'[3.0, 1.0, 0.5], "patch_size": [32, 64, 64], "normalization_schemes": '
    b'["ZScoreNormalization"]}}}'
)
_DATASET = (
    b'{"channel_names": {"0": "T2w"}, "labels": {"background": 0, "lesion": 1}, '
    b'"file_ending": ".nii.gz", "licence": "CC-BY-4.0", "description": "demo"}'
)
M3D = "nnUNetTrainer__nnUNetPlans__3d_fullres"


def _members(prefix: str, checkpoint: str = "checkpoint_final.pth") -> dict[str, bytes]:
    return {
        f"{prefix}plans.json": _PLANS,
        f"{prefix}dataset.json": _DATASET,
        f"{prefix}fold_0/{checkpoint}": b"x",
    }


def _tar(path: Path, members: dict[str, bytes], link: str | None = None) -> Path:
    import io
    import tarfile

    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        if link is not None:
            info = tarfile.TarInfo(link)
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tf.addfile(info)
    return path


def test_install_zip_wrapped_in_extra_folders(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A zipped ``nnUNet_results/DatasetXXX/...`` tree installs without the wrapper."""
    members = _members(f"download/nnUNet_results/Dataset004_Hippocampus/{M3D}/")
    members["__MACOSX/._junk"] = b"x"
    r = install_model(_zip(tmp_path / "m.zip", members), nnunet_dir=dirs.root)
    (m,) = r["installed"]
    assert m["dataset"] == "Dataset004_Hippocampus" and m["configuration"] == "3d_fullres"
    assert (dirs.results / "Dataset004_Hippocampus" / M3D / "plans.json").is_file()
    assert not (dirs.results / "download").exists()
    assert not list(dirs.root.glob(".install_*"))


def test_install_tar_gz_with_only_best_checkpoint(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A tar.gz with one fold and only checkpoint_best installs and says what to pass."""
    tar = _tar(
        tmp_path / "model.tar.gz",
        _members(f"nnunet_v2/Dataset001_Hipp/{M3D}/", checkpoint="checkpoint_best.pth"),
    )
    (m,) = install_model(tar, nnunet_dir=dirs.root)["installed"]
    assert m["dataset"] == "Dataset001_Hipp"
    assert m["folds"] == [
        {
            "fold": "0",
            "checkpoints": ["checkpoint_best.pth"],
            "validation_dice": None,
            "complete": False,
        }
    ]
    assert any("checkpoint='checkpoint_best.pth'" in n for n in m["notes"])


def test_install_refuses_tar_with_links(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A tar entry that is a link is refused before anything is extracted."""
    tar = _tar(tmp_path / "m.tar.gz", _members(f"Dataset001_X/{M3D}/"), link="Dataset001_X/evil")
    with pytest.raises(ValueError, match="unsafe"):
        install_model(tar, nnunet_dir=dirs.root)
    assert not any(dirs.results.iterdir())


def test_install_from_folder(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A plain results folder is copied in; the source stays."""
    src = tmp_path / "from_zenodo" / "nnUNet_results"
    for name, data in _members(f"Dataset004_Hippocampus/{M3D}/").items():
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_bytes(data)
    (m,) = install_model(src.parent, nnunet_dir=dirs.root)["installed"]
    assert Path(m["model_dir"]) == dirs.results / "Dataset004_Hippocampus" / M3D
    assert (src / "Dataset004_Hippocampus" / M3D / "fold_0" / "checkpoint_final.pth").is_file()


def test_install_single_model_folder_takes_dataset_from_plans(
    dirs: NnunetDirs, tmp_path: Path
) -> None:
    """A zip of just ``<trainer>__<plans>__<cfg>/`` gets its dataset from plans.json."""
    (m,) = install_model(_zip(tmp_path / "m.zip", _members(f"{M3D}/")), nnunet_dir=dirs.root)[
        "installed"
    ]
    assert m["dataset"] == "Dataset004_Hippocampus"


def test_install_asks_for_dataset_name_when_unknown(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Without any dataset name the error asks for one; passing it installs."""
    members = _members(f"{M3D}/")
    members[f"{M3D}/plans.json"] = b'{"configurations": {}}'
    zp = _zip(tmp_path / "weights.zip", members)
    with pytest.raises(ValueError, match="Pass dataset_name"):
        install_model(zp, nnunet_dir=dirs.root)
    (m,) = install_model(zp, dataset_name="Dataset501_Mine", nnunet_dir=dirs.root)["installed"]
    assert m["dataset"] == "Dataset501_Mine"


def test_install_names_model_from_archive_name(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Bare model files are named after ``Dataset..__trainer__plans__cfg`` in the file name."""
    zp = _zip(tmp_path / f"Dataset007_Bare.{M3D}.zip", _members(""))
    (m,) = install_model(zp, nnunet_dir=dirs.root)["installed"]
    assert (m["trainer"], m["configuration"]) == ("nnUNetTrainer", "3d_fullres")
    bare = _zip(tmp_path / "weights.zip", _members(""))
    with pytest.raises(ValueError, match="<trainer>__<plans>__<configuration>"):
        install_model(bare, nnunet_dir=dirs.root)


@pytest.mark.parametrize(
    "members",
    [
        {
            "Task004_Hippocampus/nnUNetTrainerV2__nnUNetPlansv2.1/plans.pkl": b"x",
            "Task004_Hippocampus/nnUNetTrainerV2__nnUNetPlansv2.1/fold_0/"
            "model_final_checkpoint.model": b"x",
        },
        {"nnUNet/3d_fullres/x/fold_0/model_final_checkpoint.model.pkl": b"x"},
    ],
)
def test_install_names_v1_models(
    dirs: NnunetDirs, tmp_path: Path, members: dict[str, bytes]
) -> None:
    """An nnU-Net v1 model is refused with an explanation, not a generic error."""
    with pytest.raises(ValueError, match="nnU-Net v1 model"):
        install_model(_zip(tmp_path / "v1.zip", members), nnunet_dir=dirs.root)
    assert not any(dirs.results.iterdir())


def test_install_refuses_lone_checkpoint_and_truncated_archive(
    dirs: NnunetDirs, tmp_path: Path
) -> None:
    """A single .pth and a broken download each get a specific message."""
    pth = tmp_path / "checkpoint_final.pth"
    pth.write_bytes(b"x")
    with pytest.raises(ValueError, match=r"plans\.json and dataset\.json"):
        install_model(pth, nnunet_dir=dirs.root)
    broken = tmp_path / "model.zip"
    broken.write_bytes(b"PK\x03\x04 not really")
    with pytest.raises(ValueError, match="incomplete"):
        install_model(broken, nnunet_dir=dirs.root)


def test_describe_model_reports_what_the_model_expects(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Channels with normalisation, spacing in x/y/z, licence and trainer notes."""
    custom = "nnUNetTrainerDiceCELoss_noSmooth_4000epochs__nnUNetPlans__3d_fullres"
    zp = _zip(tmp_path / "m.zip", _members(f"Dataset004_Hippocampus/{custom}/"))
    (m,) = install_model(zp, nnunet_dir=dirs.root)["installed"]
    assert m["expected_input"] == {
        "channels": [{"index": 0, "name": "T2w", "normalization": "ZScoreNormalization"}],
        "spacing_xyz_mm": [0.5, 1.0, 3.0],
        "patch_size": [32, 64, 64],
    }
    assert m["licence"] == "CC-BY-4.0" and m["description"] == "demo"
    assert any("not part of nnU-Net" in n for n in m["notes"])
    standard = make_model(dirs, dataset="Dataset005_Std")
    assert describe_model(standard)["notes"] == []
