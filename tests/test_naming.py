"""MedMCP's file convention in this stack: names, places, sidecars, state migration."""

import json
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from medmcp_nnunet.tools import _jobs, _naming, _paths
from medmcp_nnunet.tools._paths import NnunetDirs, resolve_dirs
from medmcp_nnunet.tools.handoff import export_training_package
from medmcp_nnunet.tools.inference import predict
from medmcp_nnunet.tools.models import export_model
from tests.conftest import make_model, make_preprocessed

_RUNNER = "medmcp_nnunet.tools._worker.predict_worker.call"


def _fake_runner(calls: list[dict[str, Any]]):
    """The predict worker: writes each segmentation (and probabilities when asked)."""

    def fake(request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        calls.append(request)
        outs: list[str] = []
        for i, o in enumerate(request["outputs"]):
            Path(o + ".nii.gz").write_bytes(b"x")
            outs.append(o + ".nii.gz")
            if request["save_probabilities"]:
                Path(request["prob_outputs"][i] + ".npz").write_bytes(b"npz")
                Path(request["prob_outputs"][i] + ".pkl").write_bytes(b"pkl")
        return {"outputs": outs, "device": "cpu", "predict_sec": 1.0}

    return fake


def _no_preprocessor(verbose: bool) -> None:
    return None


def _touch(*paths: Path) -> None:
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"img")


# ── names ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("dataset", "configuration", "trainer", "plans", "desc"),
    [
        ("Dataset004_Hippocampus", "3d_fullres", "nnUNetTrainer", "nnUNetPlans", "nnunet004"),
        ("Dataset004_Hippocampus", "3d_lowres", "nnUNetTrainer", "nnUNetPlans", "nnunet004lowres"),
        ("Dataset004_Hippocampus", "2d", "nnUNetTrainer", "nnUNetPlans", "nnunet0042d"),
        (
            "Dataset219_AMOS",
            "3d_fullres",
            "nnUNetTrainer_250epochs",
            "nnUNetResEncUNetMPlans",
            "nnunet219resencunetm250epochs",
        ),
        ("my_model", "3d_fullres", "?", "?", "nnunetmymodel"),
    ],
)
def test_method_desc(dataset: str, configuration: str, trainer: str, plans: str, desc: str) -> None:
    """The desc is nnunet + dataset id; non-default configuration, plans, trainer follow."""
    assert _naming.method_desc(dataset, configuration, trainer, plans) == desc


def test_label_names_plain_msd_and_regions() -> None:
    """The label table's names, for every kind of dataset.json legend."""
    assert _naming.label_names({"labels": {"background": 0, "liver": 1, "tumor": 2}}) == {
        1: "liver",
        2: "tumor",
    }
    assert _naming.label_names({"labels": {"0": "background", "1": "hippocampus"}}) == {
        1: "hippocampus"
    }
    regions = {
        "labels": {"background": 0, "whole_tumor": [1, 2, 3], "core": [2, 3], "enhancing": 3},
        "regions_class_order": [1, 2, 3],
    }
    assert _naming.label_names(regions) == {1: "whole_tumor", 2: "core", 3: "enhancing"}


def test_derived_segmentations_are_recognised() -> None:
    """Our own (and other MedMCP stacks') segmentations, not images."""
    assert _naming.is_derived_segmentation("FLAIR_desc-nnunet004_dseg.nii.gz")
    assert _naming.is_derived_segmentation("FLAIR_label-lesion_desc-lstai_mask.nii.gz")
    assert not _naming.is_derived_segmentation("T1w_desc-hdbet.nii.gz")
    assert not _naming.is_derived_segmentation("case1_0000.nii.gz")


# ── predict ───────────────────────────────────────────────────────────────────────


def test_predict_writes_beside_the_input_with_sidecar_and_label_table(
    dirs: NnunetDirs, tmp_path: Path
) -> None:
    """Default: <stem>_desc-nnunet004_dseg.nii.gz beside the image, .json and .tsv with it."""
    make_model(dirs)
    img = tmp_path / "BraTS" / "patient01" / "FLAIR.nii.gz"
    _touch(img)
    calls: list[dict[str, Any]] = []
    with patch(_RUNNER, side_effect=_fake_runner(calls)):
        r = predict([str(img)], dataset="4")
    seg = img.parent / "FLAIR_desc-nnunet004_dseg.nii.gz"
    assert r["outputs"] == [str(seg)]
    assert r["sidecars"] == [str(img.parent / "FLAIR_desc-nnunet004_dseg.json")]
    assert r["label_tables"] == [str(img.parent / "FLAIR_desc-nnunet004_dseg.tsv")]
    assert r["probabilities"] == []
    assert r["batch"]["output_dir"] == str(img.parent)
    sidecar = json.loads(Path(r["sidecars"][0]).read_text())
    assert sidecar["Sources"] == [str(img)]
    assert sidecar["GeneratedBy"][0] == {
        "Name": "medmcp-nnunet",
        "Tool": "predict",
        "Version": sidecar["GeneratedBy"][0]["Version"],
    }
    assert sidecar["Parameters"]["dataset"] == "Dataset004_Hippocampus"
    assert sidecar["Parameters"]["folds"] == ["0"]
    assert sidecar["Parameters"]["channel_order"] == ["MRI"]
    assert sidecar["Parameters"]["device"] == "cpu"
    table = Path(r["label_tables"][0]).read_text()
    assert table == "index\tname\n1\tanterior\n2\tposterior\n"


def test_predict_into_a_named_folder_keeps_the_names(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A folder the user named is used as is; the files keep the convention's names."""
    make_model(dirs)
    img = tmp_path / "data" / "s1.nii.gz"
    _touch(img)
    out = tmp_path / "my segmentations"
    with patch(_RUNNER, side_effect=_fake_runner([])):
        r = predict([str(img)], dataset="4", output_dir=out)
    assert r["outputs"] == [str(out / "s1_desc-nnunet004_dseg.nii.gz")]
    assert (out / "s1_desc-nnunet004_dseg.json").is_file()
    assert (out / "s1_desc-nnunet004_dseg.tsv").is_file()
    assert not any(p.name != "s1.nii.gz" for p in img.parent.iterdir())


def test_predict_probabilities_are_probseg(dirs: NnunetDirs, tmp_path: Path) -> None:
    """save_probabilities: <stem>_desc-nnunet004_probseg.npz (+ .pkl) with a sidecar."""
    make_model(dirs)
    img = tmp_path / "ct.nii.gz"
    _touch(img)
    calls: list[dict[str, Any]] = []
    with patch(_RUNNER, side_effect=_fake_runner(calls)):
        r = predict([str(img)], dataset="4", save_probabilities=True)
    assert calls[0]["prob_outputs"] == [str(tmp_path / "ct_desc-nnunet004_probseg")]
    assert r["probabilities"] == [str(tmp_path / "ct_desc-nnunet004_probseg.npz")]
    sidecar = json.loads((tmp_path / "ct_desc-nnunet004_probseg.json").read_text())
    assert sidecar["Labels"] == {"1": "anterior", "2": "posterior"}


def test_predict_a_folder_again_ignores_its_segmentations(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Segmentations written beside the images are never taken for new cases."""
    make_model(dirs)
    _touch(tmp_path / "in" / "a.nii.gz", tmp_path / "in" / "b.nii.gz")
    with patch(_RUNNER, side_effect=_fake_runner([])):
        first = predict(input_dir=tmp_path / "in", dataset="4")
        again = predict(input_dir=tmp_path / "in", dataset="4")
    assert [Path(o).name for o in first["outputs"]] == [
        "a_desc-nnunet004_dseg.nii.gz",
        "b_desc-nnunet004_dseg.nii.gz",
    ]
    assert (again["batch"]["found"], again["batch"]["skipped"]) == (2, 2)


def test_prediction_job_writes_sidecars_as_it_goes(
    dirs: NnunetDirs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The background batch writes each segmentation's sidecar and label table."""
    pytest.importorskip("torch")
    from medmcp_nnunet.tools import _run_predict
    from medmcp_nnunet.tools.inference import prepare_start_prediction

    make_model(dirs)
    _touch(tmp_path / "in" / "a.nii.gz", tmp_path / "in" / "b.nii.gz")
    job = prepare_start_prediction(input_dir=tmp_path / "in", dataset="4")
    pred = SimpleNamespace(
        configuration_manager=SimpleNamespace(preprocessor_class=_no_preprocessor),
        dataset_json={"file_ending": ".nii.gz"},
    )

    def fake_case(pred: object, pre: object, files: list[str], final: str, *a: object) -> None:
        Path(final + ".nii.gz").write_bytes(b"x")

    def device(name: str) -> str:
        return "cpu"

    def predictor(req: object, dev: str) -> tuple[object, bool]:
        return pred, False

    def update(changes: dict[str, Any]) -> None:
        return None

    monkeypatch.setattr(_run_predict, "_device", device)
    monkeypatch.setattr(_run_predict, "_predictor", predictor)
    monkeypatch.setattr(_run_predict, "_predict_case", fake_case)
    run_batch: Any = _run_predict.run_batch  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    result = run_batch(job["request"], update)
    seg = tmp_path / "in" / "a_desc-nnunet004_dseg.nii.gz"
    assert result["outputs"][0] == str(seg)
    sidecar = json.loads(seg.with_name("a_desc-nnunet004_dseg.json").read_text())
    assert sidecar["GeneratedBy"][0]["Tool"] == "start_prediction"
    assert sidecar["Sources"] == [str(tmp_path / "in" / "a.nii.gz")]
    assert seg.with_name("a_desc-nnunet004_dseg.tsv").read_text().startswith("index\tname\n")


# ── exports ───────────────────────────────────────────────────────────────────────


def test_export_model_to_a_named_file(dirs: NnunetDirs, tmp_path: Path) -> None:
    """A zip the user named is written exactly there, with its sidecar beside it."""
    make_model(dirs)

    def fake(module: str, request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        Path(request["output_file"]).write_bytes(b"PK")
        return {}

    target = tmp_path / "share" / "hippo model.zip"
    with patch("medmcp_nnunet.tools.models.run_runner", side_effect=fake):
        r = export_model(dataset="4", output_path=target)
    assert r["zip_path"] == str(target)
    assert r["sidecar_path"] == str(tmp_path / "share" / "hippo model.json")
    assert json.loads(Path(r["sidecar_path"]).read_text())["Sources"] == [
        str(dirs.results / "Dataset004_Hippocampus" / "nnUNetTrainer__nnUNetPlans__3d_fullres")
    ]


def test_training_package_to_a_named_file(dirs: NnunetDirs, tmp_path: Path) -> None:
    """export_training_package: the named .tar, with a sidecar."""
    make_preprocessed(dirs)
    target = tmp_path / "pkg.tar"
    r = export_training_package("4", output_path=target)
    assert r["package_path"] == str(target)
    sidecar = json.loads((tmp_path / "pkg.json").read_text())
    assert sidecar["Parameters"]["dataset"] == "Dataset004_Hippocampus"


def test_exports_without_a_workspace_stay_with_nnunet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No workspace (nnunet_dir named, nothing mounted): <nnunet_dir>/exports as before."""
    for var in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results", "MEDMCP_NNUNET_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("MEDMCP_WORKSPACE", raising=False)
    monkeypatch.setattr(_naming, "workspace", lambda: None)
    d = resolve_dirs(tmp_path / "nn")
    d.ensure()
    make_preprocessed(d)
    r = export_training_package("4", nnunet_dir=d.root)
    assert Path(r["package_path"]).parent == d.exports


# ── workspace state ───────────────────────────────────────────────────────────────


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace with nnU-Net's folders where they were before the convention."""
    for var in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results", "MEDMCP_NNUNET_DIR"):
        monkeypatch.delenv(var, raising=False)
    ws = tmp_path / "ws"
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(ws))
    old = ws / "nnunet"
    (old / "raw" / "Dataset004_Hippocampus").mkdir(parents=True)
    (old / "results" / "Dataset004_Hippocampus" / "m" / "fold_0").mkdir(parents=True)
    (old / "predictions" / "Dataset004_Hippocampus").mkdir(parents=True)
    (old / "predictions" / "Dataset004_Hippocampus" / "s1_seg.nii.gz").write_bytes(b"x")
    jdir = old / "jobs" / "train1"
    jdir.mkdir(parents=True)
    (jdir / "state.json").write_text(
        json.dumps(
            {
                "job_id": "train1",
                "kind": "train",
                "status": "done",
                "log": str(jdir / "job.log"),
                "output_folder": str(old / "results" / "Dataset004_Hippocampus" / "m" / "fold_0"),
                "request": {"smauglab_config": str(jdir / "smauglab_config.json")},
            }
        )
    )
    jdir2 = old / "jobs" / "predict1"
    jdir2.mkdir()
    (jdir2 / "state.json").write_text(
        json.dumps(
            {
                "job_id": "predict1",
                "kind": "predict",
                "status": "done",
                "output_dir": str(old / "predictions" / "Dataset004_Hippocampus"),
            }
        )
    )
    return ws


def test_old_nnunet_folder_is_moved_on_first_use(workspace: Path) -> None:
    """<ws>/nnunet moves to .medmcp-workspace/nnunet; records and predictions follow."""
    old = workspace / "nnunet"
    d = resolve_dirs()
    new = workspace / ".medmcp-workspace" / "nnunet"
    assert d.root == new and not old.exists() and d.note == ""
    assert (new / "raw" / "Dataset004_Hippocampus").is_dir()
    moved_pred = workspace / "results" / "medmcp" / "nnunet" / "predictions"
    assert (moved_pred / "Dataset004_Hippocampus" / "s1_seg.nii.gz").is_file()
    assert not (new / "predictions").exists()
    train = json.loads((new / "jobs" / "train1" / "state.json").read_text())
    assert train["log"] == str(new / "jobs" / "train1" / "job.log")
    assert train["output_folder"] == str(new / "results/Dataset004_Hippocampus/m/fold_0")
    assert train["request"]["smauglab_config"] == str(
        new / "jobs" / "train1" / "smauglab_config.json"
    )
    pred = json.loads((new / "jobs" / "predict1" / "state.json").read_text())
    assert pred["output_dir"] == str(moved_pred / "Dataset004_Hippocampus")
    assert resolve_dirs().root == new  # second use: nothing left to move


def test_no_move_while_a_job_runs(workspace: Path) -> None:
    """A running training keeps the old folder in use until it has ended."""
    old = workspace / "nnunet"
    _jobs.write_state(
        old / "jobs" / "train1",
        {
            "job_id": "train1",
            "kind": "train",
            "status": "running",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "heartbeat_at": time.time(),
        },
    )
    d = resolve_dirs()
    assert d.root == old.resolve()
    assert "train1" in d.note and "running" in d.note
    assert d.describe()["note"] == d.note
    assert not (workspace / ".medmcp-workspace" / "nnunet").exists()
    _jobs.write_state(old / "jobs" / "train1", {"job_id": "train1", "status": "done"})
    assert resolve_dirs().root == workspace.resolve() / ".medmcp-workspace" / "nnunet"
    assert not old.exists()


def test_no_move_of_a_mount_point(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A separate drive mounted at <ws>/nnunet would be copied: it stays in use where it is."""
    old = (workspace / "nnunet").resolve()
    real = os.path.ismount

    def ismount(p: str | Path) -> bool:
        return Path(p) == old or real(p)

    monkeypatch.setattr(_paths.os.path, "ismount", ismount)
    d = resolve_dirs()
    assert d.root == old and "mount point" in d.note
    assert old.is_dir()


def test_environment_override_wins_and_moves_nothing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """MEDMCP_NNUNET_DIR keeps working; the old folder is left alone."""
    monkeypatch.setenv("MEDMCP_NNUNET_DIR", str(tmp_path / "elsewhere"))
    assert resolve_dirs().root == (tmp_path / "elsewhere").resolve()
    assert (workspace / "nnunet").is_dir()
    assert not (workspace / ".medmcp-workspace").exists()


def test_old_default_passed_as_nnunet_dir_means_the_default(workspace: Path) -> None:
    """nnunet_dir=<ws>/nnunet (the old default, e.g. from an old chat) is moved and used."""
    d = resolve_dirs(workspace / "nnunet")
    assert d.root == workspace.resolve() / ".medmcp-workspace" / "nnunet"
    assert (d.raw / "Dataset004_Hippocampus").is_dir()
    other = workspace / "mine"
    assert resolve_dirs(other).root == other.resolve()


def test_detached_job_keeps_its_record_where_job_status_looks(
    dirs: NnunetDirs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job process resolves the same root (no nnUNet_* from the launcher)."""
    from medmcp_nnunet.tools import background

    monkeypatch.delenv(background.JOBS_ENV, raising=False)
    seen: dict[str, Any] = {}

    class _Proc:
        pid = 0
        returncode = 0

        def poll(self) -> int:
            return 0

    def popen(cmd: list[str], **kw: Any) -> _Proc:
        seen.update(kw["env"])
        return _Proc()

    monkeypatch.setattr(background.subprocess, "Popen", popen)
    background.start(dirs, "p1", "start_prediction", {}, gpu=False)
    assert not {"nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"} & set(seen)
    monkeypatch.setattr(os, "environ", {**os.environ, **seen})
    assert resolve_dirs().jobs == dirs.jobs
