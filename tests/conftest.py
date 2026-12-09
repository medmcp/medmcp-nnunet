"""Shared fixtures: a throwaway nnU-Net folder tree."""

import json
from pathlib import Path
from typing import Any

import pytest

from medmcp_nnunet.tools._paths import NnunetDirs, resolve_dirs


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NnunetDirs:
    """Resolved, created nnU-Net folders in a workspace at tmp_path (no ambient env leaks in).

    The workspace default: ``<tmp_path>/.medmcp-workspace/nnunet``; outputs derived
    from images in tmp_path go beside them.
    """
    for var in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results", "MEDMCP_NNUNET_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    d = resolve_dirs()
    d.ensure()
    return d


def make_model(
    dirs: NnunetDirs,
    dataset: str = "Dataset004_Hippocampus",
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans",
    configuration: str = "3d_fullres",
    folds: dict[str, list[str]] | None = None,
    channels: list[str] | None = None,
    trained_here: bool = True,
    plans_config: dict[str, object] | None = None,
) -> Path:
    """Create a fake trained-model folder; ``folds`` maps fold -> checkpoint names.

    ``plans_config`` is the configuration's entry in plans.json (spacing, median image
    size, ...). ``trained_here`` also writes the training job's record, which is what tells a
    model of this workspace from one that came from elsewhere.
    """
    mdir = dirs.results / dataset / f"{trainer}__{plans}__{configuration}"
    mdir.mkdir(parents=True)
    if trained_here:
        jdir = dirs.jobs / f"{dataset}__{configuration}__fold0__{trainer}__{plans}"
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "state.json").write_text(
            json.dumps(
                {
                    "status": "done",
                    "request": {
                        "dataset_name": dataset,
                        "trainer": trainer,
                        "plans": plans,
                        "configuration": configuration,
                    },
                }
            )
        )
    (mdir / "plans.json").write_text(
        json.dumps(
            {
                "configurations": {configuration: plans_config or {}},
                "transpose_forward": [0, 1, 2],
            }
        )
    )
    ch = channels or ["MRI"]
    (mdir / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {str(i): c for i, c in enumerate(ch)},
                "labels": {"background": 0, "anterior": 1, "posterior": 2},
                "file_ending": ".nii.gz",
            }
        )
    )
    (mdir / "dataset_fingerprint.json").write_text("{}")
    for fold, ckpts in (folds or {"0": ["checkpoint_final.pth"]}).items():
        fdir = mdir / f"fold_{fold}"
        (fdir / "validation").mkdir(parents=True)
        for c in ckpts:
            (fdir / c).write_bytes(b"x")
        if "checkpoint_final.pth" in ckpts:
            (fdir / "progress.png").write_bytes(b"png")
            (fdir / "validation" / "summary.json").write_text(
                json.dumps({"foreground_mean": {"Dice": 0.8123}})
            )
    return mdir


def plan_now(dirs: NnunetDirs, dataset: str = "4", **kwargs: Any) -> Any:
    """What the plan_and_preprocess job does: validate the call, then run nnU-Net."""
    from medmcp_nnunet.tools.dataset import prepare_plan, run_plan

    job = prepare_plan(dataset, nnunet_dir=dirs.root, **kwargs)
    return run_plan(job["dirs"], job["request"])


def make_preprocessed(
    dirs: NnunetDirs,
    dataset: str = "Dataset004_Hippocampus",
    plans: str = "nnUNetPlans",
    configurations: tuple[str, ...] = ("2d", "3d_fullres"),
) -> None:
    """Create a fake raw dataset + plans file + preprocessed data folders."""
    (dirs.raw / dataset).mkdir(parents=True, exist_ok=True)
    (dirs.raw / dataset / "dataset.json").write_text(
        json.dumps({"channel_names": {"0": "MRI"}, "labels": {"background": 0, "a": 1}})
    )
    pre = dirs.preprocessed / dataset
    pre.mkdir(parents=True, exist_ok=True)
    cfgs = {}
    for c in configurations:
        data_id = f"{plans}_{c}"
        (pre / data_id).mkdir(exist_ok=True)
        cfgs[c] = {
            "data_identifier": data_id,
            "patch_size": [40, 56] if c == "2d" else [40, 56, 40],
            "batch_size": 9,
            "spacing": [1.0, 1.0, 1.0],
            "median_image_size_in_voxels": [36, 50, 35],
            "architecture": {"network_class_name": "x.PlainConvUNet"},
        }
    (pre / f"{plans}.json").write_text(json.dumps({"configurations": cfgs}))
