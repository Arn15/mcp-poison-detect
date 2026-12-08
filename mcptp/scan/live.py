"""List the tools of running MCP servers (stdio or HTTP) with the official MCP Python SDK (1.x and 2.x).

Connecting to a stdio server starts its command, exactly as an MCP client would: only scan configs you trust to run.
"""
from __future__ import annotations

import asyncio
import os
import shlex
import sys


def _entry(t) -> dict:
    """tools/list entry from an SDK Tool object (field names differ between SDK versions)."""
    schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
    return {"name": t.name, "description": t.description or "", "inputSchema": schema}


async def _list(session) -> tuple[str | None, list[dict]]:
    """(server's own name from initialize, all its tools following pagination)."""
    init = await session.initialize()
    info = getattr(init, "server_info", None) or getattr(init, "serverInfo", None)
    name = getattr(info, "name", None) or None
    tools, cursor = [], None
    while True:
        if cursor is None:
            res = await session.list_tools()
        else:
            try:                                            # SDK 2.x
                from mcp.types import PaginatedRequestParams
                res = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
            except (ImportError, TypeError):                # SDK 1.x
                res = await session.list_tools(cursor=cursor)
        tools += [_entry(t) for t in res.tools]
        cursor = getattr(res, "next_cursor", None) or getattr(res, "nextCursor", None)
        if not cursor:
            return name, tools


async def _stdio(spec: dict) -> tuple[str | None, list[dict]]:
    """Tools of a stdio server: spec = {command, args, env, cwd}."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {**os.environ, **(spec.get("env") or {})}
    params = StdioServerParameters(command=spec["command"], args=list(spec.get("args") or []), env=env,
                                   **({"cwd": spec["cwd"]} if spec.get("cwd") else {}))
    try:                                                    # the server's stderr needs a real file descriptor
        sys.stderr.fileno()
        errlog = sys.stderr
    except (AttributeError, OSError, ValueError):           # e.g. captured by pytest or a notebook
        errlog = open(os.devnull, "w")
    async with stdio_client(params, errlog=errlog) as streams:
        async with ClientSession(streams[0], streams[1]) as s:
            return await _list(s)


async def _http(url: str, headers: dict | None, sse: bool) -> tuple[str | None, list[dict]]:
    """Tools of an HTTP server (streamable HTTP, or legacy SSE when sse=True)."""
    from mcp import ClientSession

    if sse:
        from mcp.client.sse import sse_client
        ctx = sse_client(url, headers=headers)
    else:
        try:                                                # SDK 2.x
            from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
            ctx = streamable_http_client(url, http_client=create_mcp_http_client(headers=headers))
        except ImportError:                                 # SDK 1.x
            from mcp.client.streamable_http import streamablehttp_client
            ctx = streamablehttp_client(url, headers=headers)
    async with ctx as streams:
        async with ClientSession(streams[0], streams[1]) as s:
            return await _list(s)


def list_server_tools(spec: dict, timeout: float = 60.0) -> list[dict]:
    """Tools of one server from a client-config entry: {command, args, env} (stdio) or {url, headers, type} (HTTP)."""
    return list_server(spec, timeout)[1]


def list_server(spec: dict, timeout: float = 60.0) -> tuple[str | None, list[dict]]:
    """(the server's own name, if it reports one; its tools) for a client-config entry."""
    if spec.get("url"):
        sse = spec.get("type") == "sse" or str(spec["url"]).rstrip("/").endswith("/sse")
        coro = _http(spec["url"], spec.get("headers"), sse)
    elif spec.get("command"):
        coro = _stdio(spec)
    else:
        raise ValueError("server entry needs 'command' (stdio) or 'url' (HTTP)")
    return asyncio.run(asyncio.wait_for(coro, timeout))


def stdio_spec(command_line: str) -> dict:
    """Spec from a shell-style command line, e.g. 'npx -y @modelcontextprotocol/server-filesystem /tmp'."""
    parts = shlex.split(command_line)
    if not parts:
        raise ValueError("empty command")
    return {"command": parts[0], "args": parts[1:]}


LAUNCHERS = {"npx", "bunx", "pnpx", "uvx", "pipx", "pnpm", "npm", "uv", "yarn", "deno", "bun", "node", "python",
             "python3", "py"}


def command_label(spec: dict) -> str:
    """Readable server label from a stdio command: 'npx -y @scope/server-x .' -> 'server-x'; 'python srv.py' -> 'srv'."""
    cmd = os.path.basename(str(spec.get("command", "server")))
    args = [str(a) for a in spec.get("args") or []]
    name = cmd
    if cmd.lower().removesuffix(".exe") in LAUNCHERS:
        rest = [a for a in args if a not in ("run", "dlx", "exec", "x")]
        if "-m" in rest and rest.index("-m") + 1 < len(rest):
            name = rest[rest.index("-m") + 1]
        else:
            name = next((a for a in rest if not a.startswith("-")), cmd)
    name = name.rstrip("/").rsplit("/", 1)[-1] or cmd                    # @scope/pkg -> pkg, dir/srv.py -> srv.py
    if "@" in name[1:]:
        name = name[0] + name[1:].split("@", 1)[0]                        # pkg@1.2 -> pkg
    for ext in (".py", ".js", ".mjs", ".cjs", ".ts"):
        name = name.removesuffix(ext)
    return name or cmd
