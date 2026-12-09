"""Tests for nnU-Net folder resolution and naming helpers."""

from pathlib import Path

import pytest

from medmcp_nnunet.tools import _paths
from medmcp_nnunet.tools._paths import (
    NnunetDirs,
    detect_workspace_mount,
    find_dataset_name,
    image_ending,
    image_stem,
    resolve_dirs,
)

_ENV = (
    "nnUNet_raw",
    "nnUNet_preprocessed",
    "nnUNet_results",
    "MEDMCP_NNUNET_DIR",
    "MEDMCP_WORKSPACE",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ambient nnU-Net / MedMCP variables out of resolution."""
    for var in _ENV:
        monkeypatch.delenv(var, raising=False)


def _mountinfo(tmp_path: Path, mounts: list[tuple[str, str]]) -> Path:
    lines = ["22 1 0:21 / / rw,relatime - overlay overlay rw"]
    for i, (mp, fstype) in enumerate(mounts):
        lines.append(f"{30 + i} 22 259:2 {mp} {mp} rw,relatime - {fstype} /dev/nvme0n1p2 rw")
    f = tmp_path / "mountinfo"
    f.write_text("\n".join(lines) + "\n")
    return f


def test_argument_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit nnunet_dir beats every environment variable."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path / "ws"))
    d = resolve_dirs(tmp_path / "mine")
    assert d.root == (tmp_path / "mine").resolve()
    assert d.raw == d.root / "raw" and d.results == d.root / "results"
    assert d.source == "nnunet_dir argument"


def test_nnunet_env_trio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A host with nnU-Net already configured keeps its folders."""
    for var, sub in (("nnUNet_raw", "r"), ("nnUNet_preprocessed", "p"), ("nnUNet_results", "x")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    d = resolve_dirs()
    assert (d.raw, d.preprocessed, d.results) == (tmp_path / "r", tmp_path / "p", tmp_path / "x")
    assert d.env() == {
        "nnUNet_raw": str(tmp_path / "r"),
        "nnUNet_preprocessed": str(tmp_path / "p"),
        "nnUNet_results": str(tmp_path / "x"),
    }


def test_workspace_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MEDMCP_WORKSPACE gives <workspace>/.medmcp-workspace/nnunet."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    assert resolve_dirs().root == tmp_path.resolve() / ".medmcp-workspace" / "nnunet"


def test_mount_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside a container the workspace bind mount is found in mountinfo."""
    ws = tmp_path / "ws"
    (ws / "external_drives").mkdir(parents=True)
    libdir = tmp_path / "usr_like"
    libdir.mkdir()
    info = _mountinfo(
        tmp_path,
        [
            (str(ws), "ext4"),
            (str(ws / "external_drives"), "ext4"),  # nested: ignored
            ("/etc/hosts", "ext4"),
            ("/usr/lib/aarch64-linux-gnu", "ext4"),  # CDI driver libraries
            ("/proc/sys", "proc"),
        ],
    )
    assert detect_workspace_mount(info) == ws
    monkeypatch.setattr(_paths, "detect_workspace_mount", lambda: ws)
    d = resolve_dirs()
    assert d.root == ws / ".medmcp-workspace" / "nnunet"
    assert "workspace mount" in d.source


def test_mount_detection_ambiguous(tmp_path: Path) -> None:
    """Two unrelated top-level mounts: refuse to guess."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert (
        detect_workspace_mount(_mountinfo(tmp_path, [(str(a), "ext4"), (str(b), "ext4")])) is None
    )


def test_unresolvable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """No hint at all: the error tells the caller to pass nnunet_dir."""
    monkeypatch.setattr(_paths, "detect_workspace_mount", lambda: None)
    with pytest.raises(RuntimeError, match="nnunet_dir"):
        resolve_dirs()


def test_find_dataset_name(dirs: NnunetDirs) -> None:
    """Ids resolve to full names; ambiguity and absence are errors."""
    (dirs.raw / "Dataset004_Hippocampus").mkdir()
    assert find_dataset_name(dirs, "4") == "Dataset004_Hippocampus"
    assert find_dataset_name(dirs, 4) == "Dataset004_Hippocampus"
    assert find_dataset_name(dirs, "Dataset004_Hippocampus") == "Dataset004_Hippocampus"
    with pytest.raises(FileNotFoundError):
        find_dataset_name(dirs, "5")
    (dirs.results / "Dataset004_Other").mkdir()
    with pytest.raises(ValueError, match="ambiguous"):
        find_dataset_name(dirs, "004")
    with pytest.raises(ValueError):
        find_dataset_name(dirs, "hippo")


@pytest.mark.parametrize(
    ("name", "stem", "ending"),
    [
        ("a/sub-01_T1w.nii.gz", "sub-01_T1w", ".nii.gz"),
        ("case_0000.nii", "case_0000", ".nii"),
        ("x.MHA", "x", ".mha"),
        ("y.nrrd", "y", ".nrrd"),
    ],
)
def test_image_names(name: str, stem: str, ending: str) -> None:
    """Image stems strip the full (double) extension."""
    assert image_stem(Path(name)) == stem
    assert image_ending(Path(name)) == ending
