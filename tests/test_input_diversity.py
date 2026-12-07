"""Regression tests for the input-diversity hardening (synthetic images only).

Each test mirrors a case of the open-data matrix: MSD 4D files, nnU-Net raw folders with a
missing or extra channel, reordered channels, non-consecutive labels, header mismatches,
tiny datasets, one folder per case, DICOM folders and unsupported formats, and on the
prediction side 4D/2D inputs, channels on different grids, NaNs and the wrong modality.
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813

from medmcp_nnunet.tools import training
from medmcp_nnunet.tools._paths import NnunetDirs
from medmcp_nnunet.tools._worker import WorkerError
from medmcp_nnunet.tools.dataset import create_dataset, integrity_errors
from medmcp_nnunet.tools.inference import check_inputs, modality_warnings, predict
from tests.conftest import make_model, make_preprocessed, plan_now

LABELS = ["background", "anterior", "posterior"]
_RUNNER = "medmcp_nnunet.tools._worker.predict_worker.call"


def _img(
    path: Path,
    arr: np.ndarray,
    spacing: tuple[float, ...] | None = None,
    direction: tuple[float, ...] | None = None,
) -> str:
    img = sitk.GetImageFromArray(arr)
    if spacing is not None:
        img.SetSpacing(spacing)  # pyright: ignore[reportUnknownMemberType]
    if direction is not None:
        img.SetDirection(direction)  # pyright: ignore[reportUnknownMemberType]
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))
    return str(path)


def _write_4d(path: Path, volumes: list[np.ndarray]) -> str:
    """A 4D image with one 3D volume per entry (the MSD multi-channel layout)."""
    untyped: Any = sitk  # SimpleITK's stubs leave JoinSeries untyped
    img: sitk.Image = untyped.JoinSeries([sitk.GetImageFromArray(v) for v in volumes])
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))
    return str(path)


def _label(values: tuple[int, ...] = (1, 2)) -> np.ndarray:
    lab = np.zeros((6, 7, 8), dtype=np.uint8)
    for i, v in enumerate(values):
        lab[1 + 2 * i : 3 + 2 * i, 1:3, 1:3] = v
    return lab


def _vol() -> np.ndarray:
    return np.random.default_rng(0).random((6, 7, 8)).astype(np.float32)


def _msd_4d(root: Path, n: int = 2, volumes: int = 2) -> Path:
    """An MSD task folder whose images hold every channel in one 4D file."""
    for i in range(n):
        volume_list = [_vol() + v for v in range(volumes)]
        _write_4d(root / "imagesTr" / f"prostate_{i:02d}.nii.gz", volume_list)
        _img(root / "labelsTr" / f"prostate_{i:02d}.nii.gz", _label())
    (root / "dataset.json").write_text(
        json.dumps(
            {
                "modality": {"0": "T2", "1": "ADC"},
                "labels": {"0": "background", "1": "PZ", "2": "TZ"},
            }
        )
    )
    return root


def _raw(root: Path, n: int = 3, channels: int = 2) -> Path:
    """An nnU-Net raw folder (``<case>_<ch:04d>``) with a v2 dataset.json."""
    for i in range(n):
        for c in range(channels):
            _img(root / "imagesTr" / f"case_{i:02d}_{c:04d}.nii.gz", _vol())
        _img(root / "labelsTr" / f"case_{i:02d}.nii.gz", _label())
    names = ["T2", "ADC", "DWI"][:channels]
    (root / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {str(i): c for i, c in enumerate(names)},
                "labels": {"background": 0, "PZ": 1, "TZ": 2},
                "file_ending": ".nii.gz",
            }
        )
    )
    return root


# ---------------------------------------------------------------- create_dataset


def test_msd_4d_images_are_split_into_channels(dirs: NnunetDirs, tmp_path: Path) -> None:
    """An MSD folder with 4D multi-channel images becomes one 3D file per channel."""
    src = _msd_4d(tmp_path / "Task05")
    r = create_dataset(5, "Prostate", source_dir=src, nnunet_dir=dirs.root)
    assert r["created"], r["errors"]
    assert r["channel_names"] == ["T2", "ADC"]
    files = sorted((dirs.raw / "Dataset005_Prostate" / "imagesTr").iterdir())
    assert [f.name for f in files][:2] == ["prostate_00_0000.nii.gz", "prostate_00_0001.nii.gz"]
    second = sitk.ReadImage(str(files[1]))
    assert second.GetDimension() == 3
    assert float(sitk.GetArrayFromImage(second).min()) >= 1.0  # volume 1, not volume 0


def test_4d_file_for_one_channel_is_refused(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A 4D file passed as a single channel names the volumes and how to proceed."""
    src = _msd_4d(tmp_path / "Task05", n=1)
    r = create_dataset(
        5,
        "P",
        [[str(src / "imagesTr" / "prostate_00.nii.gz")]],
        [str(src / "labelsTr" / "prostate_00.nii.gz")],
        ["MR"],
        ["background", "PZ", "TZ"],
        nnunet_dir=dirs.root,
    )
    assert not r["created"]
    assert "4D with 2 volumes" in r["errors"][0]
    assert "split automatically" in r["errors"][0]


def test_4d_file_with_wrong_number_of_volumes(dirs: NnunetDirs, tmp_path: Path) -> None:
    """One file for three channels must hold three volumes."""
    src = _msd_4d(tmp_path / "Task05", n=1, volumes=2)
    r = create_dataset(
        5,
        "P",
        [[str(src / "imagesTr" / "prostate_00.nii.gz")]],
        [str(src / "labelsTr" / "prostate_00.nii.gz")],
        ["T2", "ADC", "DWI"],
        ["background", "PZ", "TZ"],
        nnunet_dir=dirs.root,
    )
    assert not r["created"]
    assert "with 2 volumes" in r["errors"][0] and "3 channels" in r["errors"][0]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("delete", "missing case_01_0001"),
        ("add", "extra case_01_0002"),
    ],
)
def test_raw_folder_missing_or_extra_channel(
    dirs: NnunetDirs, tmp_path: Path, change: str, expected: str
) -> None:
    """A case without (or with an additional) channel file is named with the file."""
    src = _raw(tmp_path / "raw")
    f = src / "imagesTr" / "case_01_0001.nii.gz"
    if change == "delete":
        f.unlink()
    else:
        f.with_name("case_01_0002.nii.gz").write_bytes(f.read_bytes())
    with pytest.raises(ValueError, match=expected):
        create_dataset(5, "P", source_dir=src, nnunet_dir=dirs.root)


def test_channel_order_against_dataset_json_is_refused(dirs: NnunetDirs, tmp_path: Path) -> None:
    """channel_names that reorder dataset.json's channels would mislabel the files."""
    src = _raw(tmp_path / "raw")
    with pytest.raises(ValueError, match="reorders"):
        create_dataset(5, "P", source_dir=src, channel_names=["ADC", "T2"], nnunet_dir=dirs.root)
    r = create_dataset(5, "P", source_dir=src, channel_names=["T2", "ADC"], nnunet_dir=dirs.root)
    assert r["created"]


def test_non_consecutive_legend_in_dataset_json(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A {0, 1, 4} legend says that nnU-Net needs consecutive values, and how to remap."""
    src = _raw(tmp_path / "raw", channels=1)
    meta = json.loads((src / "dataset.json").read_text())
    meta["labels"] = {"background": 0, "PZ": 1, "TZ": 4}
    (src / "dataset.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=r"not consecutive.*4->2"):
        create_dataset(5, "P", source_dir=src, nnunet_dir=dirs.root)


def test_non_consecutive_label_values_are_summarised(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Values outside the legend are listed together with the consecutive-values rule."""
    img = _img(tmp_path / "a.nii.gz", _vol())
    lab = _img(tmp_path / "a_seg.nii.gz", _label((1, 100)))
    r = create_dataset(5, "P", [[img]], [lab], ["MRI"], LABELS, nnunet_dir=dirs.root)
    assert not r["created"]
    assert "{0, 1, 100}" in r["errors"][0] and "consecutive" in r["errors"][0]


def test_spacing_mismatch_is_an_error_direction_a_warning(dirs: NnunetDirs, tmp_path: Path) -> None:
    """nnU-Net refuses differing spacing, so create_dataset does; direction only warns."""
    img = _img(tmp_path / "a.nii.gz", _vol())
    lab = _img(tmp_path / "a_seg.nii.gz", _label(), spacing=(1.5, 1.5, 1.5))
    r = create_dataset(5, "P", [[img]], [lab], ["MRI"], LABELS, nnunet_dir=dirs.root)
    assert not r["created"]
    assert "spacing" in r["errors"][0] and "resample" in r["errors"][0]

    flipped = (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    lab = _img(tmp_path / "b_seg.nii.gz", _label(), direction=flipped)
    r = create_dataset(6, "Q", [[img]], [lab], ["MRI"], LABELS, nnunet_dir=dirs.root)
    assert r["created"], r["errors"]
    assert any("direction differ" in w for w in r["warnings"])


def test_tiny_dataset_warns_about_cross_validation(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Fewer than five cases: the result says to train fold='all'."""
    img = _img(tmp_path / "a.nii.gz", _vol())
    lab = _img(tmp_path / "a_seg.nii.gz", _label())
    r = create_dataset(5, "P", [[img]], [lab], ["MRI"], LABELS, nnunet_dir=dirs.root)
    assert r["created"]
    assert "fold='all'" in r["warnings"][0]


def test_case_ids_from_folders_when_file_names_repeat(dirs: NnunetDirs, tmp_path: Path) -> None:
    """case_x/imaging.nii.gz + case_x/segmentation.nii.gz (KiTS) take the folder name."""
    images: list[list[str] | str] = []
    labels: list[str] = []
    for c in ("case_00001", "case 00002.v1"):
        images.append([_img(tmp_path / c / "imaging.nii.gz", _vol())])
        labels.append(_img(tmp_path / c / "segmentation.nii.gz", _label()))
    r = create_dataset(5, "K", images, labels, ["CT"], LABELS, nnunet_dir=dirs.root)
    assert r["created"], r["errors"]
    names = sorted(p.name for p in (dirs.raw / "Dataset005_K" / "labelsTr").iterdir())
    assert names == ["case_00001.nii.gz", "case_00002_v1.nii.gz"]


def test_dicom_folder_and_unsupported_formats(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A folder, a .mhd and mixed endings each get a message saying what to convert."""
    lab = _img(tmp_path / "a_seg.nii.gz", _label())
    series = tmp_path / "series"
    series.mkdir()
    with pytest.raises(ValueError, match="DICOM series"):
        create_dataset(5, "P", [[str(series)]], [lab], ["MR"], LABELS, nnunet_dir=dirs.root)
    mhd = _img(tmp_path / "a.mhd", _vol())
    with pytest.raises(ValueError, match=r"cannot read \.mhd.*\.mha"):
        create_dataset(5, "P", [[mhd]], [lab], ["MR"], LABELS, nnunet_dir=dirs.root)
    nii = _img(tmp_path / "a.nii", _vol())
    with pytest.raises(ValueError, match=r"Convert the \.nii files"):
        create_dataset(5, "P", [[nii], [nii]], [lab, lab], ["MR"], LABELS, nnunet_dir=dirs.root)


# ---------------------------------------------------------------- planning


_LOG = """Some output
Error: Spacing mismatch between segmentation and corresponding images.
Spacing images: [1.0, 1.0, 1.0].
Spacing seg: [1.5, 1.5, 1.5].

Traceback (most recent call last):
RuntimeError: Some images have errors.
"""


def test_plan_failure_quotes_nnunet_integrity_errors(dirs: NnunetDirs) -> None:
    """A failed integrity check leads with nnU-Net's own Error lines, not a traceback."""
    make_preprocessed(dirs)

    def failing(module: str, request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        Path(kw["log_path"]).write_text(_LOG)
        raise RuntimeError("RuntimeError: Some images have errors.")

    with (
        patch("medmcp_nnunet.tools.dataset.run_runner", side_effect=failing),
        pytest.raises(RuntimeError, match=r"dataset check failed.*\n- Error: Spacing mismatch"),
    ):
        plan_now(dirs)


def test_integrity_errors_reads_blocks(tmp_path: Path) -> None:
    """Each Error block is joined into one line; a missing log gives nothing."""
    log = tmp_path / "log.txt"
    log.write_text(_LOG)
    (block,) = integrity_errors(log)
    assert block.startswith("Error: Spacing mismatch") and "Spacing seg: [1.5" in block
    assert integrity_errors(tmp_path / "none.txt") == []


def test_plan_warns_about_a_configuration_nnunet_did_not_plan(dirs: NnunetDirs) -> None:
    """Asking for 3d_lowres on small images says why nothing was preprocessed."""
    make_preprocessed(dirs, configurations=("2d", "3d_fullres"))
    with patch("medmcp_nnunet.tools.dataset.run_runner", return_value={}):
        r = plan_now(dirs, configurations=["3d_lowres"])
    assert r["preprocessed_configurations"] == []
    assert "3d_lowres was not planned" in r["warnings"][0]


# ---------------------------------------------------------------- training


def test_cross_validation_fold_needs_five_cases(dirs: NnunetDirs) -> None:
    """Fold 0 of a three-case dataset is refused; fold 'all' and custom splits are not."""
    make_preprocessed(dirs, configurations=("3d_fullres",))
    labels_tr = dirs.raw / "Dataset004_Hippocampus" / "labelsTr"
    labels_tr.mkdir()
    for i in range(3):
        (labels_tr / f"c{i}.nii.gz").write_bytes(b"x")
    with pytest.raises(ValueError, match=r"only 3 training case.*fold='all'"):
        training.prepare_start("4", nnunet_dir=dirs.root)
    assert training.prepare_start("4", fold="all", nnunet_dir=dirs.root)[1]["fold"] == "all"
    (dirs.preprocessed / "Dataset004_Hippocampus" / "splits_final.json").write_text("[]")
    assert training.prepare_start("4", nnunet_dir=dirs.root)[1]["fold"] == "0"


# ---------------------------------------------------------------- predict


def test_check_inputs_refuses_4d_2d_and_mismatched_channels(tmp_path: Path) -> None:
    """Header checks before nnU-Net runs: each refusal says what to give instead."""
    a = _img(tmp_path / "a.nii.gz", _vol())
    four = _write_4d(tmp_path / "4d.nii.gz", [_vol(), _vol()])
    with pytest.raises(ValueError, match="4D with 2 volumes"):
        check_inputs([[four]], ["MRI"], 3)
    flat = _img(tmp_path / "2d.nii.gz", _vol()[0])
    with pytest.raises(ValueError, match="2D image, but this is a 3D model"):
        check_inputs([[flat]], ["MRI"], 3)
    check_inputs([[flat]], ["MRI"], 2)  # fine for a 2D model
    small = _img(tmp_path / "small.nii.gz", _vol()[:3])
    with pytest.raises(ValueError, match="share one voxel grid"):
        check_inputs([[a, small]], ["T1", "FLAIR"], 3)
    check_inputs([[a, a]], ["T1", "FLAIR"], 3)


@pytest.mark.parametrize(
    ("kwargs", "what"),
    [
        ({"spacing": (1.2, 1.0, 1.0)}, "voxel spacing"),
        ({"origin": (5.0, 0.0, 0.0)}, "origin"),
        ({"direction": (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)}, "orientation"),
    ],
)
def test_channels_on_another_grid_are_refused(
    tmp_path: Path, kwargs: dict[str, tuple[float, ...]], what: str
) -> None:
    """Same shape is not enough: spacing, origin and orientation must match channel 0."""
    a = _img(tmp_path / "qsm.nii.gz", _vol())
    img = sitk.GetImageFromArray(_vol())
    if "spacing" in kwargs:
        img.SetSpacing(kwargs["spacing"])  # pyright: ignore[reportUnknownMemberType]
    if "origin" in kwargs:
        img.SetOrigin(kwargs["origin"])  # pyright: ignore[reportUnknownMemberType]
    if "direction" in kwargs:
        img.SetDirection(kwargs["direction"])  # pyright: ignore[reportUnknownMemberType]
    b = str(tmp_path / "t1w.nii.gz")
    sitk.WriteImage(img, b)
    with pytest.raises(ValueError, match=f"channel 1 \\('T1w', t1w.nii.gz\\).*{what}"):
        check_inputs([[a, b]], ["QSM", "T1w"], 3)


def test_small_origin_offset_reads_as_a_difference(tmp_path: Path) -> None:
    """0.011 mm prints the same at 4 digits, so the message states the offset and the limit."""
    a = _img(tmp_path / "qsm.nii.gz", _vol())
    img = sitk.GetImageFromArray(_vol())
    img.SetOrigin((108.8, 0.0, 0.0))  # pyright: ignore[reportUnknownMemberType]
    b = str(tmp_path / "t1w.nii.gz")
    sitk.WriteImage(img, b)
    ref = sitk.GetImageFromArray(_vol())
    ref.SetOrigin((108.811, 0.0, 0.0))  # pyright: ignore[reportUnknownMemberType]
    sitk.WriteImage(ref, a)
    with pytest.raises(ValueError, match=r"differs by up to 0\.011 mm; allowed 0\.01 mm"):
        check_inputs([[a, b]], ["QSM", "T1w"], 3)


def test_predict_refuses_a_dicom_folder(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A series folder as input gets the convert-to-NIfTI message."""
    make_model(dirs)
    with pytest.raises(ValueError, match="DICOM series"):
        predict([str(tmp_path)], dataset="4", nnunet_dir=dirs.root)


def test_predict_relays_a_runner_refusal_without_traceback(
    dirs: NnunetDirs, tmp_path: Path
) -> None:
    """The worker's ValueError (NaN input) reaches the user as a ValueError."""
    make_model(dirs)
    img = tmp_path / "a.nii.gz"
    img.write_bytes(b"img")
    err = WorkerError("ValueError: a.nii.gz contains NaN\n--- output tail ---\nTraceback ...")
    with patch(_RUNNER, side_effect=err), pytest.raises(ValueError, match="NaN") as info:
        predict([str(img)], dataset="4", nnunet_dir=dirs.root)
    assert "Traceback" not in str(info.value)


def test_modality_warnings() -> None:
    """A CT for an MR model and an MR for a CT model are flagged; plausible inputs are not."""
    mr = [{"name": "MRI", "normalization": "ZScoreNormalization"}]
    ct = [{"name": "CT", "normalization": "CTNormalization"}]
    ct_image = [[{"min": -1024.0, "p01": -1000.0}]]
    mr_image = [[{"min": 0.0, "p01": 3.0}]]
    assert "looks like a CT" in modality_warnings(mr, ct_image)[0]
    assert "does not look like a CT" in " ".join(modality_warnings(ct, mr_image))
    assert modality_warnings(mr, mr_image) == []
    assert modality_warnings(ct, ct_image) == []
    assert modality_warnings(ct, [[{}]]) == []
