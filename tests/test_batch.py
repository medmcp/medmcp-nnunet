"""Batch prediction: cases from a folder or a table, skipping, failures, background jobs."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from medmcp_nnunet import job
from medmcp_nnunet.tools import _batch, _jobs, _run_predict, background
from medmcp_nnunet.tools._paths import NnunetDirs
from medmcp_nnunet.tools.inference import (
    SYNC_MAX_CASES,
    predict,
    prepare_start_prediction,
    start_prediction,
)
from medmcp_nnunet.tools.models import describe_model
from tests.conftest import make_model

_RUNNER = "medmcp_nnunet.tools._worker.predict_worker.call"


def _touch(*paths: Path) -> None:
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"img")


def _fake_runner(calls: list[dict[str, Any]], fail: set[int] | None = None):
    def fake(request: dict[str, Any], **kw: Any) -> dict[str, Any]:
        calls.append(request)
        outs: list[str] = []
        failed: list[dict[str, Any]] = []
        for i, o in enumerate(request["outputs"]):
            if fail and i in fail:
                failed.append({"index": i, "error": "image.nii.gz contains NaN"})
                continue
            Path(o + ".nii.gz").write_bytes(b"x")
            outs.append(o + ".nii.gz")
        return {"outputs": outs, "failed": failed, "device": "cuda", "predict_sec": 1.0}

    return fake


# ── finding the cases ─────────────────────────────────────────────────────────────


def test_folder_per_case_pattern_names_cases_by_folder(tmp_path: Path) -> None:
    """'*/image.nii.gz': the folder is the case id; other files are ignored."""
    for c in ("c01", "c02"):
        _touch(tmp_path / c / "image.nii.gz", tmp_path / c / "label.nii.gz")
    found = _batch.from_folder(tmp_path, "*/image.nii.gz", ["CT"])
    assert [c.case_id for c in found.cases] == ["c01", "c02"]
    assert found.cases[0].files == [str(tmp_path / "c01" / "image.nii.gz")]


def test_folder_multichannel_patterns_pair_by_case(tmp_path: Path) -> None:
    """One pattern per channel; a case without one channel is reported, not run."""
    _touch(tmp_path / "s1_T1.nii.gz", tmp_path / "s1_FLAIR.nii.gz", tmp_path / "s2_T1.nii.gz")
    found = _batch.from_folder(tmp_path, ["*_T1.nii.gz", "*_FLAIR.nii.gz"], ["T1", "FLAIR"])
    assert [(c.case_id, [Path(f).name for f in c.files]) for c in found.cases] == [
        ("s1", ["s1_T1.nii.gz", "s1_FLAIR.nii.gz"])
    ]
    assert found.problems[0]["case"] == "s2" and "FLAIR" in found.problems[0]["reason"]
    with pytest.raises(ValueError, match="one pattern per channel"):
        _batch.from_folder(tmp_path, "*_T1.nii.gz", ["T1", "FLAIR"])


def test_folder_without_pattern_groups_nnunet_layout(tmp_path: Path) -> None:
    """<case>_0000/_0001 files are grouped; plain files are one case each."""
    _touch(*(tmp_path / "a" / f"x{i}_{c:04d}.nii.gz" for i in (1, 2) for c in (0, 1)))
    found = _batch.from_folder(tmp_path / "a", None, ["T1", "T2"])
    assert [c.case_id for c in found.cases] == ["x1", "x2"]
    _touch(tmp_path / "b" / "p.nii.gz", tmp_path / "b" / "q.nii.gz", tmp_path / "b" / "._p.nii.gz")
    found = _batch.from_folder(tmp_path / "b", None, ["CT"])
    assert [c.case_id for c in found.cases] == ["p", "q"]


def test_table_with_template_and_filter(tmp_path: Path) -> None:
    """case_column + path_template, rows kept by filter; paths relative to the table."""
    (tmp_path / "cases.csv").write_text("case,split\nc1,test\nc2,train\nc3,test\n")
    found = _batch.from_table(
        tmp_path / "cases.csv",
        ["CT"],
        case_column="case",
        path_template="data/{case}/image.nii.gz",
        row_filter="split=test",
    )
    assert [c.case_id for c in found.cases] == ["c1", "c3"]
    assert found.cases[1].files == [str(tmp_path / "data" / "c3" / "image.nii.gz")]
    with pytest.raises(ValueError, match="split has values"):
        _batch.from_table(
            tmp_path / "cases.csv",
            ["CT"],
            case_column="case",
            path_template="{case}.nii.gz",
            row_filter={"split": "val"},
        )
    with pytest.raises(ValueError, match="no column"):
        _batch.from_table(tmp_path / "cases.csv", ["CT"], path_column="path")


def test_table_path_columns_in_channel_order(tmp_path: Path) -> None:
    """A TSV with one path column per channel; an empty cell fails that case only."""
    (tmp_path / "t.tsv").write_text(
        "id\tt1\tflair\nA\t/x/A_t1.nii.gz\t/x/A_fl.nii.gz\nB\t/x/B.nii.gz\t\n"
    )
    found = _batch.from_table(
        tmp_path / "t.tsv", ["T1", "FLAIR"], path_column=["t1", "flair"], case_column="id"
    )
    assert [c.case_id for c in found.cases] == ["A"]
    assert found.cases[0].files == ["/x/A_t1.nii.gz", "/x/A_fl.nii.gz"]
    assert found.problems == [{"case": "B", "reason": "no path in column 'flair'"}]


# ── predict ───────────────────────────────────────────────────────────────────────


def test_predict_folder_skips_existing_and_reports_failures(
    dirs: NnunetDirs, tmp_path: Path
) -> None:
    """Existing outputs are skipped; a case that fails is listed and the rest are written.

    All cases' files are called image.nii.gz, so in one named folder they are named
    by case id.
    """
    mdir = make_model(dirs)
    for c in ("c1", "c2", "c3"):
        _touch(tmp_path / "in" / c / "image.nii.gz")
    out = tmp_path / "out"
    _touch(out / "c1_desc-nnunet004_dseg.nii.gz")
    calls: list[dict[str, Any]] = []
    with patch(_RUNNER, side_effect=_fake_runner(calls, fail={1})):
        r = predict(
            input_dir=tmp_path / "in", pattern="*/image.nii.gz", model_dir=mdir, output_dir=out
        )
    (req,) = calls
    assert req["continue_on_error"] is True and len(req["cases"]) == 2
    b = r["batch"]
    assert (b["found"], b["skipped"], b["to_predict"], b["written"], b["failed"]) == (3, 1, 2, 1, 1)
    assert b["failed_cases"] == [{"case": "c3", "reason": "image.nii.gz contains NaN"}]
    assert r["outputs"] == [str(out / "c2_desc-nnunet004_dseg.nii.gz")]
    assert r["sidecars"] == [str(out / "c2_desc-nnunet004_dseg.json")]
    assert r["label_tables"] == [str(out / "c2_desc-nnunet004_dseg.tsv")]
    assert "skipped" in r["_render"]


def test_predict_table_missing_file_does_not_stop_the_batch(
    dirs: NnunetDirs, tmp_path: Path
) -> None:
    """A row whose image is missing is a failed case; the others run."""
    mdir = make_model(dirs)
    _touch(tmp_path / "a.nii.gz")
    (tmp_path / "t.csv").write_text("name,path\na,a.nii.gz\nb,b.nii.gz\n")
    calls: list[dict[str, Any]] = []
    with patch(_RUNNER, side_effect=_fake_runner(calls)):
        r = predict(
            cases_table=tmp_path / "t.csv",
            path_column="path",
            case_column="name",
            model_dir=mdir,
            output_dir=tmp_path / "o",
        )
    assert r["batch"]["written"] == 1
    assert r["batch"]["failed_cases"][0]["case"] == "b"
    assert "Input not found" in r["batch"]["failed_cases"][0]["reason"]


def test_predict_needs_exactly_one_way_to_name_cases(dirs: NnunetDirs, tmp_path: Path) -> None:
    """Images and input_dir together, or neither, is refused."""
    mdir = make_model(dirs)
    with pytest.raises(ValueError, match="Name the cases one way"):
        predict(model_dir=mdir)
    with pytest.raises(ValueError, match="Name the cases one way"):
        predict([str(tmp_path / "a.nii.gz")], input_dir=tmp_path, model_dir=mdir)


def test_large_batch_is_sent_to_start_prediction(dirs: NnunetDirs, tmp_path: Path) -> None:
    """More cases than one call should run: the refusal says what to call instead."""
    mdir = make_model(dirs)
    _touch(*(tmp_path / "in" / f"c{i:03d}.nii.gz" for i in range(SYNC_MAX_CASES + 1)))
    with patch(_RUNNER) as runner, pytest.raises(ValueError, match="start_prediction"):
        predict(input_dir=tmp_path / "in", model_dir=mdir, output_dir=tmp_path / "o")
    runner.assert_not_called()


# ── background prediction ─────────────────────────────────────────────────────────


def test_start_prediction_asks_a_core_for_a_job(
    dirs: NnunetDirs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With MEDMCP_JOBS=1 nothing runs here; the job id is the one the job will use."""
    monkeypatch.setenv(background.JOBS_ENV, "1")
    make_model(dirs)
    _touch(*(tmp_path / "in" / f"c{i}.nii.gz" for i in range(3)))
    args: dict[str, Any] = {
        "input_dir": tmp_path / "in",
        "dataset": "4",
        "output_dir": tmp_path / "o",
        "nnunet_dir": dirs.root,
    }
    with patch(_RUNNER) as runner:
        r = start_prediction(**args)
    runner.assert_not_called()
    assert r["status"] == "requested" and r.get("medmcp_job") == {"name": r["job_id"]}
    assert r["batch"]["to_predict"] == 3 and r["output_dir"] == str(tmp_path / "o")
    assert "job_status" in r["_render"]
    assert prepare_start_prediction(**args)["job_id"] == r["job_id"]


def test_start_prediction_refuses_while_a_training_runs(
    dirs: NnunetDirs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two GPU jobs at once only with allow_concurrent."""
    import os
    import socket
    import time

    monkeypatch.setenv(background.JOBS_ENV, "1")
    make_model(dirs)
    _touch(tmp_path / "in" / "c.nii.gz", tmp_path / "in" / "d.nii.gz")
    _jobs.write_state(
        _jobs.job_dir(dirs, "train1"),
        {
            "job_id": "train1",
            "kind": "train",
            "status": "running",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "heartbeat_at": time.time(),
        },
    )
    with pytest.raises(RuntimeError, match="Another GPU job"):
        start_prediction(input_dir=tmp_path / "in", dataset="4", nnunet_dir=dirs.root)
    r = start_prediction(
        input_dir=tmp_path / "in", dataset="4", allow_concurrent=True, nnunet_dir=dirs.root
    )
    assert r["status"] == "requested"


@pytest.fixture
def quiet_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the test process's own stdio, process group and SIGTERM handler."""

    def noop(*args: object) -> None:
        return None

    monkeypatch.setattr(job, "_redirect_output", noop)
    monkeypatch.setattr(job.os, "setpgid", noop)
    monkeypatch.setattr(job.signal, "signal", noop)


def test_prediction_job_runs_and_reports_status(
    dirs: NnunetDirs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet_job: None
) -> None:
    """`call start_prediction` validates again, runs the batch, and job_status reports it."""
    mdir = make_model(dirs)
    _touch(*(tmp_path / "in" / f"c{i}.nii.gz" for i in range(3)))
    seen: dict[str, Any] = {}

    def fake_batch(request: dict[str, Any], update: Any) -> dict[str, Any]:
        seen["request"] = request
        progress = {
            "total": 3,
            "done": 3,
            "written": 2,
            "skipped": 0,
            "failed": 1,
            "current": None,
            "case_sec_mean": 2.0,
        }
        failed = [{"case": "c1", "reason": "boom"}]
        update({"progress": progress, "failed_cases": failed})
        return {"progress": progress, "failed_cases": failed}

    monkeypatch.setattr(_run_predict, "run_batch", fake_batch)
    arguments = {
        "input_dir": str(tmp_path / "in"),
        "model_dir": str(mdir),
        "output_dir": str(tmp_path / "o"),
        "nnunet_dir": str(dirs.root),
    }
    assert job.call("start_prediction", json.dumps(arguments)) == 0
    assert [c["case_id"] for c in seen["request"]["cases"]] == ["c0", "c1", "c2"]
    (jdir,) = [p for p in dirs.jobs.iterdir() if p.name.startswith("predict__")]
    status = background.job_status(jdir.name, nnunet_dir=dirs.root)
    assert status["kind"] == "predict" and status["status"] == "done"
    assert (status["to_predict"], status["written"], status["failed"]) == (3, 2, 1)
    assert status["output_dir"] == str(tmp_path / "o")
    listed = background.job_status(nnunet_dir=dirs.root)["jobs"]
    assert [j["kind"] for j in listed] == ["train", "predict"]
    # A prediction job naming a model does not make that model "trained here".
    other = make_model(dirs, dataset="Dataset005_Other", trained_here=False)
    assert describe_model(other)["dataset"] == "Dataset005_Other"


def test_core_progress_for_a_prediction() -> None:
    """The core's jobs list shows cases done, failures and time left."""
    state = {
        "kind": "predict",
        "progress": {"total": 10, "done": 4, "failed": 1, "case_sec_mean": 60.0},
    }
    out = job.core_progress(state)
    assert out == {"fraction": 0.4, "text": "case 4/10 · 1 failed · ~6 min left"}


def test_stop_job_on_a_finished_job(dirs: NnunetDirs) -> None:
    """Stopping a job that is not running reports its status and what continues it."""
    _jobs.write_state(
        _jobs.job_dir(dirs, "p1"), {"job_id": "p1", "kind": "predict", "status": "done"}
    )
    r = background.stop_job("p1", nnunet_dir=dirs.root)
    assert r["status"] == "done" and "start_prediction" in r["_render"]
    with pytest.raises(FileNotFoundError):
        background.stop_job("nope", nnunet_dir=dirs.root)
