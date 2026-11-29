"""medmcp-nnunet: nnU-Net v2 training and inference as MCP tools."""

from importlib.metadata import PackageNotFoundError, version

# pyproject.toml is the only place the version is written; this reads it back
# from the installed distribution.
try:
    __version__ = version("medmcp-nnunet")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0.0.0+local"
