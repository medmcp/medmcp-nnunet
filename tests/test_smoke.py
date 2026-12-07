"""Smoke tests: the server registers its tools and satisfies autodiscovery."""

import subprocess
import sys

import pytest

from medmcp_nnunet import __version__
from medmcp_nnunet.server import mcp

EXPECTED_TOOLS = {
    "list_models",
    "predict",
    "start_prediction",
    "job_status",
    "stop_job",
    "install_model",
    "export_model",
    "create_dataset",
    "plan_and_preprocess",
    "start_training",
    "training_status",
    "stop_training",
    "resume_training",
    "export_training_package",
}


def test_version_is_string() -> None:
    """The package exposes a ``__version__`` string."""
    assert isinstance(__version__, str)
    assert __version__


def test_version_comes_from_pyproject() -> None:
    """pyproject.toml is the single source of the version; nothing restates it."""
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert __version__ == tomllib.loads(pyproject.read_text())["project"]["version"]


def test_server_reports_the_stack_version() -> None:
    """The MCP handshake names this stack's version, not the mcp library's."""
    options = mcp._mcp_server.create_initialization_options()  # pyright: ignore[reportPrivateUsage]
    assert options.server_version == __version__


@pytest.mark.asyncio
async def test_server_registers_expected_tools() -> None:
    """Exactly the documented tool surface is registered."""
    tools = await mcp.list_tools()
    assert {t.name for t in tools} == EXPECTED_TOOLS


def test_server_does_not_import_heavy_libraries() -> None:
    """Importing the server must not pull in torch / nnU-Net / SimpleITK / numpy.

    They print to stdout (the JSON-RPC channel) and slow start-up; they belong in
    the child processes only. Checked in a fresh interpreter, since other tests
    import them.
    """
    code = (
        "import sys, medmcp_nnunet.server, medmcp_nnunet.job; "
        "print(sorted(m for m in ('torch', 'nnunetv2', 'SimpleITK', 'numpy') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout


def test_server_config_satisfies_autodiscovery() -> None:
    """`server_config()` is the contract with the medmcp core's discovery."""
    from pathlib import Path

    from medmcp_nnunet.server import server_config

    cfg = server_config()

    assert isinstance(cfg.get("name"), str) and cfg["name"], "name is required"
    assert isinstance(cfg.get("command"), str) and cfg["command"], "command is required"

    skills = cfg.get("skills_path")
    assert isinstance(skills, str) and Path(skills).is_dir(), (
        "skills_path must point at a directory that ships with the package"
    )

    for key in ("tool_timeout_sec", "startup_timeout_sec"):
        value = cfg.get(key)
        if value is not None:
            assert isinstance(value, (int, float)), f"{key} must be a number"
            assert value > 0, f"{key} must be positive"


def test_skills_have_matching_names() -> None:
    """Each skill's frontmatter ``name`` matches its directory."""
    from pathlib import Path

    from medmcp_nnunet.server import server_config

    root = Path(str(server_config()["skills_path"]))
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    assert [d.name for d in dirs] == ["nnunet-inference", "nnunet-training", "prl-counting"]
    for d in dirs:
        text = (d / "SKILL.md").read_text()
        assert text.startswith("---\n")
        assert f"\nname: {d.name}\n" in text
