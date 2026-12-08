"""MCP tool-poisoning scanner: score MCP tool descriptions with the adversarially trained detector and decide, per
server, which tools to admit (registry-relative calibration with approved-only anchors, as in the report).

Light by design: imports nothing from the research code (no scikit-learn, data or attack modules).
    pip install "mcptp[scan] @ git+https://github.com/Arn15/mcp-poison-detect"
    mcp-poison-scan tools.json
"""
from .policy import Verdict, decide_server
from .tools import Tool, load_tool_file

__all__ = ["Tool", "Verdict", "decide_server", "load_tool_file"]
