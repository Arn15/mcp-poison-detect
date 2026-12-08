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


async def _list(session) -> list[dict]:
    """All tools of an initialized session, following pagination."""
    await session.initialize()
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
            return tools


async def _stdio(spec: dict) -> list[dict]:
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


async def _http(url: str, headers: dict | None, sse: bool) -> list[dict]:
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
