"""export_training_package: a planned dataset packed for training elsewhere."""

import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from medmcp_nnunet.tools._paths import NnunetDirs
from medmcp_nnunet.tools.handoff import export_training_package

NAME = "Dataset042_HippocampusMSD"


def _planned(dirs: NnunetDirs, *, split: bool = True, preprocessed: bool = False) -> None:
    raw = dirs.raw / NAME
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        (raw / sub).mkdir(parents=True)
    for i in range(3):
        (raw / "imagesTr" / f"case{i}_0000.nii.gz").write_bytes(b"img")
        (raw / "labelsTr" / f"case{i}.nii.gz").write_bytes(b"lab")
    (raw / "imagesTs" / "test_0000.nii.gz").write_bytes(b"test")
    (raw / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "MRI"},
                "labels": {"background": 0, "Anterior": 1, "Posterior": 2},
                "numTraining": 3,
                "file_ending": ".nii.gz",
            }
        )
    )
    pre = dirs.preprocessed / NAME
    pre.mkdir(parents=True)
    (pre / "nnUNetPlans.json").write_text(json.dumps({"configurations": {"3d_fullres": {}}}))
    (pre / "dataset.json").write_text("{}")
    (pre / "dataset_fingerprint.json").write_text("{}")
    if split:
        (pre / "splits_final.json").write_text(json.dumps([{"train": ["case0"], "val": ["case1"]}]))
    if preprocessed:
        (pre / "nnUNetPlans_3d_fullres").mkdir()
        (pre / "nnUNetPlans_3d_fullres" / "case0.b2nd").write_bytes(b"arr")


def _names(path: str) -> set[str]:
    with tarfile.open(path) as tar:
        return set(tar.getnames())


def test_package_holds_raw_data_plans_split_and_scripts(dirs: NnunetDirs) -> None:
    """Training cases, plans and split travel; test images and arrays do not."""
    _planned(dirs, preprocessed=True)
    r = export_training_package("42", nnunet_dir=dirs.root)
    top = f"{NAME}_training"
    names = _names(r["package_path"])
    assert f"{top}/nnUNet_raw/{NAME}/imagesTr/case0_0000.nii.gz" in names
    assert f"{top}/nnUNet_raw/{NAME}/labelsTr/case2.nii.gz" in names
    assert f"{top}/nnUNet_preprocessed/{NAME}/nnUNetPlans.json" in names
    assert f"{top}/nnUNet_preprocessed/{NAME}/splits_final.json" in names
    assert {f"{top}/README.md", f"{top}/train.sh", f"{top}/train_slurm.sh"} <= names
    assert not any("imagesTs" in n for n in names)
    assert not any("nnUNetPlans_3d_fullres" in n for n in names)
    assert r["num_cases"] == 3
    assert r["folds"] == ["0", "1", "2", "3", "4"]
    results = dirs.root.parents[1] / "results" / "medmcp" / "nnunet"
    assert r["package_path"] == str(results / f"{NAME}__training.tar")
    assert r["sidecar_path"] == str(results / f"{NAME}__training.json")
    assert any(c.startswith("nnUNetv2_preprocess -d 42 ") for c in r["commands"])
    assert "approved for this data" in r["_render"]


def test_include_preprocessed_packs_the_arrays_and_skips_preprocessing(
    dirs: NnunetDirs,
) -> None:
    """include_preprocessed adds the arrays; no preprocessing command then."""
    _planned(dirs, preprocessed=True)
    r = export_training_package(NAME, include_preprocessed=True, nnunet_dir=dirs.root)
    assert any(n.endswith("nnUNetPlans_3d_fullres/case0.b2nd") for n in _names(r["package_path"]))
    assert not any("nnUNetv2_preprocess" in c for c in r["commands"])


def test_refuses_a_dataset_that_was_not_planned(dirs: NnunetDirs) -> None:
    """Without plans there is nothing that fixes how to train."""
    _planned(dirs)
    (dirs.preprocessed / NAME / "nnUNetPlans.json").unlink()
    with pytest.raises(FileNotFoundError, match="plan_and_preprocess"):
        export_training_package("42", nnunet_dir=dirs.root)


def test_refuses_a_configuration_the_plans_do_not_have(dirs: NnunetDirs) -> None:
    """A configuration missing from the plans is refused with the ones there are."""
    _planned(dirs)
    with pytest.raises(ValueError, match=r"not in nnUNetPlans\.json"):
        export_training_package("42", configuration="2d", nnunet_dir=dirs.root)


def test_without_a_split_says_nnunet_makes_the_default_one(dirs: NnunetDirs) -> None:
    """Before the first training here there is no split file; the result says so."""
    _planned(dirs, split=False)
    r = export_training_package("42", folds=[0], nnunet_dir=dirs.root)
    assert "default 5-fold split" in r["_render"]
    assert r["folds"] == ["0"]


def test_scripts_run_the_right_commands(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Unpacked, train.sh preprocesses once and trains each fold with the shipped plans."""
    _planned(dirs)
    r = export_training_package("42", folds=[0, 3], nnunet_dir=dirs.root)
    dest = tmp_path / "remote"
    dest.mkdir()
    with tarfile.open(r["package_path"]) as tar:
        tar.extractall(dest, filter="data")
    # Stand-ins for nnU-Net's commands that log their arguments and environment.
    fake = tmp_path / "bin"
    fake.mkdir()
    log = tmp_path / "calls.log"
    for cmd in ("nnUNetv2_preprocess", "nnUNetv2_train"):
        (fake / cmd).write_text(f'#!/bin/sh\necho "{cmd} $* raw=$nnUNet_raw" >> {log}\n')
        (fake / cmd).chmod(0o755)
    pkg = dest / f"{NAME}_training"
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}
    subprocess.run(["bash", str(pkg / "train.sh")], check=True, env=env, timeout=30)
    calls = log.read_text().splitlines()
    assert calls == [
        f"nnUNetv2_preprocess -d 42 -plans_name nnUNetPlans -c 3d_fullres -np 8 "
        f"raw={pkg}/nnUNet_raw",
        f"nnUNetv2_train 42 3d_fullres 0 -tr nnUNetTrainer -p nnUNetPlans raw={pkg}/nnUNet_raw",
        f"nnUNetv2_train 42 3d_fullres 3 -tr nnUNetTrainer -p nnUNetPlans raw={pkg}/nnUNet_raw",
    ]
    subprocess.run(["bash", "-n", str(pkg / "train_slurm.sh")], check=True)
    assert "#SBATCH --array=0-1" in (pkg / "train_slurm.sh").read_text()
