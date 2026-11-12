"""nnU-Net and torch code that runs only in child processes (inference, training jobs).

Never imported by the MCP server. Excluded from pyright: nnU-Net and torch ship no
type stubs.
"""
