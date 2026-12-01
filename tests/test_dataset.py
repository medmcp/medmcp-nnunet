"""Tests for create_dataset (real validation runner, tiny images) and plan_and_preprocess."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813

from medmcp_nnunet.tools._paths import NnunetDirs
from medmcp_nnunet.tools.dataset import create_dataset, plan_and_preprocess
from tests.conftest import make_preprocessed, plan_now

LABELS = ["background", "anterior", "posterior"]


def _write(path: Path, arr: np.ndarray, spacing: tuple[float, ...] = (1.0, 1.0, 1.0)) -> str:
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)  # pyright: ignore[reportUnknownMemberType]
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))
    return str(path)


def _cases(root: Path, n: int = 3, channels: int = 1) -> tuple[list[list[str] | str], list[str]]:
    rng = np.random.default_rng(0)
    images: list[list[str] | str] = []
    labels: list[str] = []
    for i in range(n):
        chans = [
            _write(root / f"sub{i}_ch{c}.nii.gz", rng.random((6, 7, 8)).astype(np.float32))
            for c in range(channels)
        ]
        lab = np.zeros((6, 7, 8), dtype=np.uint8)
        lab[1:3, 1:3, 1:3] = 1
        lab[3:5, 3:5, 3:5] = 2
        labels.append(_write(root / f"sub{i}_seg.nii.gz", lab))
        images.append(chans)
    return images, labels


def test_creates_nnunet_layout(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Valid cases produce imagesTr/<case>_0000, labelsTr/<case> and dataset.json."""
    images, labels = _cases(tmp_path / "in", n=3, channels=2)
    r = create_dataset(12, "Toy", images, labels, ["T1", "FLAIR"], LABELS, nnunet_dir=dirs.root)
    assert r["created"], r["errors"]
    ds = dirs.raw / "Dataset012_Toy"
    assert r["dataset_dir"] == str(ds)
    assert sorted(p.name for p in (ds / "imagesTr").iterdir())[:2] == [
        "sub0_0000.nii.gz",
        "sub0_0001.nii.gz",
    ]
    assert len(list((ds / "labelsTr").iterdir())) == 3
    meta: dict[str, Any] = json.loads((ds / "dataset.json").read_text())
    assert meta["channel_names"] == {"0": "T1", "1": "FLAIR"}
    assert meta["labels"] == {"background": 0, "anterior": 1, "posterior": 2}
    assert meta["numTraining"] == 3 and meta["file_ending"] == ".nii.gz"
    assert r["median_shape_xyz"] == [8, 7, 6]
    assert r["label_voxel_counts"]["anterior"] == 3 * 8


def test_single_channel_flat_list_and_symlinks(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A plain path per case is accepted for one channel; symlink mode links."""
    images, labels = _cases(tmp_path / "in", n=2)
    flat: list[list[str] | str] = [c[0] for c in images]
    r = create_dataset(
        3, "Flat", flat, labels, ["CT"], LABELS, copy_mode="symlink", nnunet_dir=dirs.root
    )
    assert r["created"]
    first = next((dirs.raw / "Dataset003_Flat" / "imagesTr").iterdir())
    assert first.is_symlink()


def test_shape_mismatch_writes_nothing(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A channel whose shape differs from its label is an error; nothing is written."""
    images, labels = _cases(tmp_path / "in", n=2)
    _write(Path(images[1][0]), np.zeros((5, 7, 8), dtype=np.float32))
    r = create_dataset(5, "Bad", images, labels, ["MRI"], LABELS, nnunet_dir=dirs.root)
    assert not r["created"]
    assert any("shape" in e for e in r["errors"])
    assert not (dirs.raw / "Dataset005_Bad").exists()


def test_label_values_out_of_range(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Label values beyond label_names are reported."""
    images, labels = _cases(tmp_path / "in", n=2)
    r = create_dataset(6, "Few", images, labels, ["MRI"], ["background", "a"], nnunet_dir=dirs.root)
    assert not r["created"]
    assert any("label values [2]" in e for e in r["errors"])


def test_spacing_mismatch_is_an_error(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Different spacing between image and label blocks, as nnU-Net's integrity check would."""
    images, labels = _cases(tmp_path / "in", n=1)
    _write(Path(images[0][0]), np.zeros((6, 7, 8), dtype=np.float32), spacing=(2.0, 1.0, 1.0))
    r = create_dataset(7, "Geo", images, labels, ["MRI"], LABELS, nnunet_dir=dirs.root)
    assert not r["created"]
    assert any("spacing" in e for e in r["errors"])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dataset_id": 0}, "between 1 and 999"),
        ({"dataset_name": "bad name"}, "dataset_name"),
        ({"label_names": ["fg", "bg"]}, "background"),
        ({"channel_names": ["T1", "T2", "DWI"], "images": [["a", "b"], ["a", "b"]]}, "channel"),
        ({"labels": []}, "labels"),
    ],
)
def test_argument_validation(
    dirs: NnunetDirs, tmp_path: Path, kwargs: dict[str, Any], match: str
) -> None:
    """Inconsistent arguments are rejected before any work."""
    images, labels = _cases(tmp_path / "in", n=2)
    args: dict[str, Any] = {
        "dataset_id": 8,
        "dataset_name": "X",
        "images": images,
        "labels": labels,
        "channel_names": ["MRI"],
        "label_names": LABELS,
        "nnunet_dir": dirs.root,
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        create_dataset(**args)


def test_one_3d_file_for_two_channels(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A single file per case for two channels must be 4D; a 3D one is reported."""
    images, labels = _cases(tmp_path / "in", n=1)
    r = create_dataset(8, "X", images, labels, ["T1", "T2"], LABELS, nnunet_dir=dirs.root)
    assert not r["created"]
    assert "one file for 2 channels" in r["errors"][0]


def test_missing_file_and_id_clash(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A missing input or a re-used dataset id is refused."""
    images, labels = _cases(tmp_path / "in", n=2)
    with pytest.raises(FileNotFoundError):
        create_dataset(
            9, "X", [["/nope.nii.gz"], images[1]], labels, ["MRI"], LABELS, nnunet_dir=dirs.root
        )
    (dirs.results / "Dataset009_Other").mkdir()
    with pytest.raises(ValueError, match="already used"):
        create_dataset(9, "X", images, labels, ["MRI"], LABELS, nnunet_dir=dirs.root)


def test_existing_dataset_needs_overwrite(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Re-creating a dataset requires overwrite=True."""
    images, labels = _cases(tmp_path / "in", n=2)
    create_dataset(10, "Again", images, labels, ["MRI"], LABELS, nnunet_dir=dirs.root)
    with pytest.raises(FileExistsError):
        create_dataset(10, "Again", images, labels, ["MRI"], LABELS, nnunet_dir=dirs.root)
    r = create_dataset(
        10, "Again", images, labels, ["MRI"], LABELS, overwrite=True, nnunet_dir=dirs.root
    )
    assert r["created"]


def test_plan_and_preprocess_builds_cli_and_summarises(dirs: NnunetDirs) -> None:
    """The nnU-Net CLI is called with the right flags; the plans are summarised."""
    make_preprocessed(dirs, configurations=("2d", "3d_fullres"))
    calls: list[dict[str, Any]] = []

    def fake_runner(module: str, request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        calls.append({"module": module, "request": request, **kw})
        return {}

    with patch("medmcp_nnunet.tools.dataset.run_runner", side_effect=fake_runner):
        r = plan_now(dirs, configurations=["3d_fullres"], num_processes=2)
    (call,) = calls
    assert call["module"] == "medmcp_nnunet.tools._run_cli"
    argv = call["request"]["argv"]
    assert argv[:4] == ["-d", "4", "-c", "3d_fullres"]
    assert "--verify_dataset_integrity" in argv and "-np" in argv
    assert call["env"]["nnUNet_raw"] == str(dirs.raw)
    assert Path(call["log_path"]).parent == dirs.preprocessed / "Dataset004_Hippocampus"
    assert r["plans"] == "nnUNetPlans"
    assert r["preprocessed_configurations"] == ["3d_fullres"]
    assert r["configurations"]["3d_fullres"]["network"] == "PlainConvUNet"


def test_plan_requires_raw_dataset(dirs: NnunetDirs) -> None:
    """Planning a dataset without dataset.json fails clearly."""
    (dirs.preprocessed / "Dataset004_Hippocampus").mkdir()
    with pytest.raises(FileNotFoundError, match="create_dataset"):
        plan_and_preprocess("4", nnunet_dir=dirs.root)


def test_case_ids_never_end_in_seg(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Label-like suffixes are stripped; nnU-Net would drop '<case>_seg' cases."""
    images, labels = _cases(tmp_path / "in", n=2)
    r = create_dataset(11, "Ids", images, labels, ["MRI"], LABELS, nnunet_dir=dirs.root)
    assert r["created"]
    names = sorted(p.name for p in (dirs.raw / "Dataset011_Ids" / "labelsTr").iterdir())
    assert names == ["sub0.nii.gz", "sub1.nii.gz"]
    with pytest.raises(ValueError, match="_seg"):
        create_dataset(
            11,
            "Ids",
            images,
            labels,
            ["MRI"],
            LABELS,
            case_ids=["a_seg", "b"],
            overwrite=True,
            nnunet_dir=dirs.root,
        )


def test_plan_processes_from_cpus_and_memory() -> None:
    """One process per CPU, capped by the memory the largest resampled case needs."""
    from medmcp_nnunet.tools.dataset import choose_num_processes

    small = [([64, 64, 48], [1.0, 1.0, 1.0])] * 3
    gib = 2**30
    assert choose_num_processes(small, 1, 20, 100 * gib)[0] == 20
    big = [([512, 512, 600], [0.8, 0.8, 1.0])] * 3  # ~157 M voxels, ~6 GiB per process
    n, nfp, note = choose_num_processes(big, 1, 20, 64 * gib)
    assert 4 <= n < 20 and nfp >= n and "GiB per process" in note
    assert choose_num_processes(big, 1, 20, 2 * gib)[0] == 1
    assert choose_num_processes(big, 1, 2, None)[0] == 2
    # A coarse case is upsampled to the median spacing: it counts larger.
    mixed = [*small, ([64, 64, 12], [1.0, 1.0, 4.0]), ([64, 64, 48], [1.0, 1.0, 1.0])]
    assert (
        choose_num_processes(mixed, 1, 64, 10**9)[0]
        == choose_num_processes([([64, 64, 48], [1.0, 1.0, 1.0])], 1, 64, 10**9)[0]
    )


def test_plan_defaults_to_3d_fullres_with_every_cpu(
    dirs: NnunetDirs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without configurations a 3D dataset preprocesses only 3d_fullres, with all CPUs."""
    from medmcp_nnunet.tools import dataset

    images, labels = _cases(tmp_path / "in", n=2)
    create_dataset(12, "Plan", images, labels, ["MRI"], LABELS, nnunet_dir=dirs.root)
    monkeypatch.setattr(dataset, "available_cpus", lambda: 16)
    monkeypatch.setattr(dataset, "available_memory_bytes", lambda: 64 * 2**30)
    job = dataset.prepare_plan("12", nnunet_dir=dirs.root)
    argv = job["request"]["argv"]
    assert argv[argv.index("-c") + 1 : argv.index("-pl")] == ["3d_fullres"]
    assert argv[argv.index("-np") + 1 :][:3] == ["16", "-npfp", "16"]
    assert job["job_id"] == "preprocess__Dataset012_Plan__nnUNetPlans"
    job = dataset.prepare_plan(
        "12", configurations=["2d", "3d_fullres"], num_processes=3, nnunet_dir=dirs.root
    )
    argv = job["request"]["argv"]
    assert argv[argv.index("-np") + 1 :][:4] == ["3", "3", "-npfp", "3"]
    assert dataset.default_configurations([([256, 256], [1.0, 1.0])]) == ["2d"]


def test_plan_and_preprocess_starts_a_job(
    dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool hands the call to the job entrypoint (or to a core that runs jobs)."""
    from medmcp_nnunet.tools import background

    make_preprocessed(dirs)
    seen: dict[str, Any] = {}

    def fake_start(d: Any, job_id: str, tool: str, arguments: dict[str, Any], **kw: Any):
        seen.update(job_id=job_id, tool=tool, arguments=arguments, **kw)
        return {"status": "running", "error": None, "note": "n", "log": "/x/job.log"}

    monkeypatch.setattr(background, "start", fake_start)
    r = plan_and_preprocess("4", num_processes=2, nnunet_dir=dirs.root)
    assert seen["tool"] == "plan_and_preprocess" and seen["gpu"] is False
    assert seen["arguments"]["num_processes"] == 2
    assert r["job_id"] == "preprocess__Dataset004_Hippocampus__nnUNetPlans"
    assert r["status"] == "running" and r["num_processes"] == 2
    assert "job_status" in r["_render"]


def _msd_folder(root: Path, n: int = 3, v2: bool = False, meta: bool = True) -> Path:
    """A Decathlon-style (or nnU-Net v2 raw) folder with imagesTr/labelsTr/dataset.json."""
    rng = np.random.default_rng(1)
    for i in range(n):
        img_name = f"case{i}_0000.nii.gz" if v2 else f"case{i}.nii.gz"
        _write(root / "imagesTr" / img_name, rng.random((6, 7, 8)).astype(np.float32))
        lab = np.zeros((6, 7, 8), dtype=np.uint8)
        lab[1:3, 1:3, 1:3] = 1
        lab[3:5, 3:5, 3:5] = 2
        _write(root / "labelsTr" / f"case{i}.nii.gz", lab)
    (root / "imagesTr" / "._case0.nii.gz").write_bytes(b"macOS resource fork")
    if meta:
        content: dict[str, Any] = (
            {"channel_names": {"0": "T2"}, "labels": {"background": 0, "ant": 1, "post": 2}}
            if v2
            else {
                "modality": {"0": "MRI"},
                "labels": {"0": "background", "1": "Anterior", "2": "Posterior"},
            }
        )
        (root / "dataset.json").write_text(json.dumps(content))
    return root


@pytest.mark.parametrize("v2", [False, True])
def test_source_dir_pairs_cases_and_reads_names(dirs: NnunetDirs, tmp_path: Path, v2: bool) -> None:
    """A folder in MSD or nnU-Net v2 layout needs no file lists."""
    src = _msd_folder(tmp_path / "src", v2=v2)
    r = create_dataset(4, "Hippo", source_dir=src, nnunet_dir=dirs.root)
    assert r["created"], r["errors"]
    assert r["num_cases"] == 3
    assert r["channel_names"] == (["T2"] if v2 else ["MRI"])
    assert r["label_names"][0] == "background" and len(r["label_names"]) == 3
    names = sorted(p.name for p in (dirs.raw / "Dataset004_Hippo" / "imagesTr").iterdir())
    assert names == ["case0_0000.nii.gz", "case1_0000.nii.gz", "case2_0000.nii.gz"]


def test_source_dir_without_dataset_json_asks_for_names(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Without dataset.json the names must be given; with them it works."""
    src = _msd_folder(tmp_path / "src", meta=False)
    with pytest.raises(ValueError, match="channel_names"):
        create_dataset(5, "NoMeta", source_dir=src, nnunet_dir=dirs.root)
    r = create_dataset(
        5, "NoMeta", channel_names=["T1"], label_names=LABELS, source_dir=src, nnunet_dir=dirs.root
    )
    assert r["created"], r["errors"]


def test_source_dir_reports_labels_without_images(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A label with no matching image is named, nothing is written."""
    src = _msd_folder(tmp_path / "src")
    (src / "imagesTr" / "case2.nii.gz").unlink()
    with pytest.raises(ValueError, match="case2"):
        create_dataset(6, "Broken", source_dir=src, nnunet_dir=dirs.root)
    assert not (dirs.raw / "Dataset006_Broken").exists()
