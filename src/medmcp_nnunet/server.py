"""MCP server entrypoint for medmcp-nnunet.

The server process only validates arguments, reads files and spawns children:
nnU-Net, torch and SimpleITK run in ``python -m medmcp_nnunet.tools._run_*`` child
processes (synchronous tools) or in the ``medmcp-nnunet-job`` background process
(training), so nothing they print can reach stdout, the JSON-RPC channel.
"""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_nnunet import __version__
from medmcp_nnunet.effects import tool_effect
from medmcp_nnunet.tools.background import job_status, stop_job
from medmcp_nnunet.tools.dataset import create_dataset, plan_and_preprocess
from medmcp_nnunet.tools.handoff import export_training_package
from medmcp_nnunet.tools.inference import predict, start_prediction
from medmcp_nnunet.tools.models import export_model, install_model, list_models
from medmcp_nnunet.tools.training import (
    resume_training,
    start_training,
    stop_training,
    training_status,
)

mcp = FastMCP("medmcp-nnunet")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

# Effects: writes_new tools write into <nnunet_dir> (nnU-Net's raw / preprocessed /
# results / jobs, workspace state), beside the input images (segmentations), into
# results/medmcp/nnunet (exports) or to the output path the caller names. The two destructive
# ones replace a whole folder there with overwrite=True, which may hold data the user
# put there: create_dataset deletes raw/DatasetXXX_Name, install_model a model folder
# under results/.

# Inference on existing models.
mcp.add_tool(list_models, **tool_effect("read_only"))
mcp.add_tool(predict, **tool_effect("writes_new"))
mcp.add_tool(start_prediction, **tool_effect("writes_new"))
mcp.add_tool(install_model, **tool_effect("destructive"))
mcp.add_tool(export_model, **tool_effect("writes_new"))
# Training new models.
mcp.add_tool(create_dataset, **tool_effect("destructive"))
mcp.add_tool(plan_and_preprocess, **tool_effect("writes_new"))
mcp.add_tool(start_training, **tool_effect("writes_new"))
mcp.add_tool(training_status, **tool_effect("read_only"))
mcp.add_tool(stop_training, **tool_effect("writes_new"))
mcp.add_tool(resume_training, **tool_effect("writes_new"))
# Any background job: prediction batch, preprocessing or training.
mcp.add_tool(job_status, **tool_effect("read_only"))
mcp.add_tool(stop_job, **tool_effect("writes_new"))
# Training on another computer.
mcp.add_tool(export_training_package, **tool_effect("writes_new"))


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-nnunet",
        "command": "medmcp-nnunet",
        "skills_path": str(_pkg_files("medmcp_nnunet") / "skills"),
        # Bounds the synchronous tools (predict runs at most 20 cases in a call).
        # Training, start_prediction and plan_and_preprocess run as background jobs.
        "tool_timeout_sec": 7200.0,
    }


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    mcp.run(transport="stdio")
