"""SmaugLab wiring: config resolution, the forced trainer, the job's env (SmaugLab mocked)."""

import json
import os
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

import pytest

from medmcp_nnunet import job
from medmcp_nnunet.tools import _proc, _run_train, training
from medmcp_nnunet.tools._paths import NnunetDirs
from tests.conftest import make_preprocessed
from tests.test_training import FakePopen

PAPER = "transform_params_one-sequence-to-segment-them-all.json"


@pytest.fixture
def smauglab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake installed SmaugLab package with three configs."""
    configs = tmp_path / "site" / "smauglab" / "configs"
    configs.mkdir(parents=True)
    (configs / PAPER).write_text(json.dumps({"GPU": {"RandomGammaGPU": {"p": 0.3}}, "CPU": {}}))
    (configs / "transform_params_gpu.json").write_text(
        json.dumps({"GPU": {"RandomInverseGPU": {}}})
    )
    (configs / "cpu_only.json").write_text(json.dumps({"CPU": {"GammaTransform": {}}, "GPU": {}}))
    spec = ModuleSpec("smauglab", None, is_package=True)
    spec.submodule_search_locations = [str(configs.parent)]
    monkeypatch.setattr(_proc, "smauglab_spec", lambda: spec)
    return configs


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> type[FakePopen]:
    """FakePopen launches, without waiting for a state the fake never writes."""
    FakePopen.instances = []
    monkeypatch.setattr(training.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(training, "_LAUNCHED", {})
    monkeypatch.setattr(training, "_STARTUP_WATCH_SEC", 0.05)
    monkeypatch.setattr(training._worker, "stop_predict_worker", lambda: None)  # pyright: ignore[reportPrivateUsage]
    return FakePopen


def _arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_paper_config_forces_trainer(
    dirs: NnunetDirs, smauglab: Path, launches: type[FakePopen]
) -> None:
    """The alias resolves to the shipped file and selects SmaugLab's trainer."""
    make_preprocessed(dirs)
    training.start_training("4", smauglab_config="paper", num_epochs=5, nnunet_dir=dirs.root)
    cmd = launches.instances[-1].cmd
    assert _arg(cmd, "--trainer") == _proc.SMAUGLAB_TRAINER
    assert _arg(cmd, "--smauglab-config") == str((smauglab / PAPER).resolve())
    assert _arg(cmd, "--num-epochs") == "5"


def test_named_and_path_configs(
    dirs: NnunetDirs, smauglab: Path, launches: type[FakePopen], tmp_path: Path
) -> None:
    """A shipped name (with or without .json) or a path to one's own config."""
    make_preprocessed(dirs)
    training.start_training("4", smauglab_config="cpu_only", nnunet_dir=dirs.root, fold="1")
    # the fake job of the first start counts as running
    own = tmp_path / "mine.json"
    own.write_text(json.dumps({"CPU": {}}))
    training.start_training(
        "4", smauglab_config=str(own), nnunet_dir=dirs.root, fold="2", allow_concurrent=True
    )
    assert _arg(launches.instances[0].cmd, "--smauglab-config").endswith("cpu_only.json")
    assert _arg(launches.instances[1].cmd, "--smauglab-config") == str(own.resolve())
    with pytest.raises(FileNotFoundError, match="cpu_only"):
        training.start_training("4", smauglab_config="nope", nnunet_dir=dirs.root)


def test_refusals(dirs: NnunetDirs, smauglab: Path, launches: type[FakePopen]) -> None:
    """Another trainer, or GPU augmentations on a 2D configuration, are refused."""
    make_preprocessed(dirs)
    with pytest.raises(ValueError, match="own trainer"):
        training.start_training(
            "4", smauglab_config="paper", trainer="nnUNetTrainer_5epochs", nnunet_dir=dirs.root
        )
    with pytest.raises(ValueError, match="3D only"):
        training.start_training(
            "4", configuration="2d", smauglab_config="paper", nnunet_dir=dirs.root
        )
    # CPU-only configs are fine in 2D
    training.start_training(
        "4", configuration="2d", smauglab_config="cpu_only", nnunet_dir=dirs.root
    )
    assert not [c for c in launches.instances[:-1]]


def test_not_installed(dirs: NnunetDirs, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the extra, the option explains how to get it."""
    make_preprocessed(dirs)
    monkeypatch.setattr(_proc, "smauglab_spec", lambda: None)
    with pytest.raises(ValueError, match=r"medmcp-nnunet\[smauglab\]"):
        training.start_training("4", smauglab_config="paper", nnunet_dir=dirs.root)


def test_child_env_finds_trainer_only_when_installed(
    smauglab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """nnUNet_extTrainer gains the shim folder (once) when SmaugLab is installed."""
    monkeypatch.setenv("nnUNet_extTrainer", "/elsewhere")
    paths = _proc.child_env()["nnUNet_extTrainer"].split(os.pathsep)
    assert paths[0] == "/elsewhere"
    shim = Path(paths[1])
    assert (shim / "smauglab_trainers.py").is_file()
    assert _proc.child_env({"nnUNet_extTrainer": os.pathsep.join(paths)})[
        "nnUNet_extTrainer"
    ] == os.pathsep.join(paths)
    monkeypatch.setattr(_proc, "smauglab_spec", lambda: None)
    assert _proc.child_env()["nnUNet_extTrainer"] == "/elsewhere"


def test_job_keeps_config_and_sets_env(
    dirs: NnunetDirs, smauglab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job keeps a copy of the config and points SmaugLab at it; resume reuses it."""

    def noop(*args: object) -> None:
        return None

    monkeypatch.setattr(job, "_redirect_output", noop)
    monkeypatch.setattr(job.os, "setpgid", noop)
    monkeypatch.setattr(job.signal, "signal", noop)
    monkeypatch.delenv("SMAUGLAB_PARAMS_JSON", raising=False)
    make_preprocessed(dirs)
    seen: dict[str, Any] = {}

    def fake_run(request: dict[str, Any], update: Any) -> dict[str, Any]:
        seen.update(request=request, env=dict(job.os.environ))
        return {}

    monkeypatch.setattr(_run_train, "run", fake_run)
    argv = ["train", "--dataset", "4", "--configuration", "3d_fullres", "--fold", "0"]
    argv += ["--trainer", _proc.SMAUGLAB_TRAINER, "--nnunet-dir", str(dirs.root)]
    args = job._parser().parse_args([*argv, "--smauglab-config", str(smauglab / PAPER)])  # pyright: ignore[reportPrivateUsage]
    assert job.train(args) == 0
    copy = Path(seen["request"]["smauglab_config"])
    assert copy.parent.parent == dirs.jobs and copy.name == "smauglab_config.json"
    assert json.loads(copy.read_text()) == json.loads((smauglab / PAPER).read_text())
    assert seen["env"]["SMAUGLAB_PARAMS_JSON"] == str(copy)
    assert str(smauglab.parent) not in seen["env"].get("nnUNet_extTrainer", "")
    assert "_ext_trainers" in seen["env"]["nnUNet_extTrainer"]
    args = job._parser().parse_args([*argv, "--continue", "--smauglab-config", str(copy)])  # pyright: ignore[reportPrivateUsage]
    assert job.train(args) == 0
    assert seen["request"]["smauglab_config"] == str(copy)
