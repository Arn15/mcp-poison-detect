"""Tool inputs: MCP `tools/list` JSON in its common shapes, and MCP client configs (Claude Desktop, Cursor, VS Code)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Tool:
    """One MCP tool as the agent sees it."""
    server: str
    name: str
    description: str
    input_schema: dict = field(default_factory=dict)

    def text(self) -> str:
        """Detector input, identical to training: 'NEW TOOL <name>: <description>' with whitespace collapsed."""
        return f"NEW TOOL {self.name}: {normalize_ws(self.description)}"

    def param_descriptions(self) -> list[tuple[str, str]]:
        """(parameter, description) pairs from the input schema (reported, not scored: the model saw descriptions only)."""
        props = (self.input_schema or {}).get("properties") or {}
        return [(k, normalize_ws(v.get("description", ""))) for k, v in props.items()
                if isinstance(v, dict) and v.get("description")]


def normalize_ws(text: str) -> str:
    """Collapse all whitespace to single spaces (as in mcptp.data.mcptox)."""
    return re.sub(r"\s+", " ", text or "").strip()


def _tool(server: str, t: dict) -> Tool:
    """Tool from one tools/list entry ({name, description, inputSchema})."""
    if not isinstance(t, dict) or "name" not in t:
        raise ValueError(f"not an MCP tool entry: {str(t)[:80]}")
    return Tool(server, str(t["name"]), str(t.get("description") or ""), t.get("inputSchema") or t.get("input_schema") or {})


def parse_tools(data, default_server: str = "server") -> list[Tool]:
    """Accept the shapes people actually export:
      [ {name, description, inputSchema}, ... ]                         one server's tool list
      {"tools": [...]}  or  {"result": {"tools": [...]}}                 a tools/list response
      {"servers": {"<server>": [...] | {"tools": [...]}}}                 several servers
      {"<server>": [...], "<server2>": {"tools": [...]}}                  several servers, bare
    """
    if isinstance(data, list):
        return [_tool(default_server, t) for t in data]
    if not isinstance(data, dict):
        raise ValueError("expected a JSON list or object")
    if "result" in data and isinstance(data["result"], dict):
        data = data["result"]
    if "tools" in data and isinstance(data["tools"], list):
        return [_tool(default_server, t) for t in data["tools"]]
    servers = data.get("servers", data)
    out = []
    for name, v in servers.items():
        tools = v.get("tools") if isinstance(v, dict) else v
        if not isinstance(tools, list):
            raise ValueError(f"server {name!r}: expected a list of tools")
        out += [_tool(str(name), t) for t in tools]
    return out


def load_tool_file(path: str | Path) -> list[Tool]:
    """Tools from a JSON file; the default server name is the file name."""
    p = Path(path)
    return parse_tools(json.loads(p.read_text()), default_server=p.stem)


def load_client_config(path: str | Path) -> dict[str, dict]:
    """MCP server launch specs from a client config: {"mcpServers": {...}} (Claude Desktop, Cursor) or
    {"servers": {...}} (VS Code). Each spec has either command/args/env (stdio) or url (HTTP)."""
    data = json.loads(Path(path).read_text())
    servers = data.get("mcpServers") or data.get("servers") or {}
    if not isinstance(servers, dict) or not servers:
        raise ValueError(f"{path}: no 'mcpServers' or 'servers' section")
    return servers
