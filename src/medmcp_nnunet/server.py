"""MCP server entrypoint for medmcp-nnunet.

The server process only validates arguments, reads files and spawns children:
nnU-Net, torch and SimpleITK run in ``python -m medmcp_nnunet.tools._run_*`` child
processes (synchronous tools) or in the ``medmcp-nnunet-job`` background process
(training), so nothing they print can reach stdout, the JSON-RPC channel.
"""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_nnunet.tools.dataset import create_dataset, plan_and_preprocess
from medmcp_nnunet.tools.handoff import export_training_package
from medmcp_nnunet.tools.inference import predict
from medmcp_nnunet.tools.models import export_model, install_model, list_models
from medmcp_nnunet.tools.training import (
    resume_training,
    start_training,
    stop_training,
    training_status,
)

mcp = FastMCP("medmcp-nnunet")

# Inference on existing models.
mcp.add_tool(list_models)
mcp.add_tool(predict)
mcp.add_tool(install_model)
mcp.add_tool(export_model)
# Training new models.
mcp.add_tool(create_dataset)
mcp.add_tool(plan_and_preprocess)
mcp.add_tool(start_training)
mcp.add_tool(training_status)
mcp.add_tool(stop_training)
mcp.add_tool(resume_training)
# Training on another computer.
mcp.add_tool(export_training_package)


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-nnunet",
        "command": "medmcp-nnunet",
        "skills_path": str(_pkg_files("medmcp_nnunet") / "skills"),
        # Bounds the synchronous tools (predict on many cases, plan_and_preprocess on
        # a large dataset). Training never runs inside a tool call.
        "tool_timeout_sec": 7200.0,
    }


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    mcp.run(transport="stdio")
