"""mcp-poison-scan: flag poisoned MCP tool descriptions before an agent loads them.

  mcp-poison-scan tools.json                         # exported tools/list output (one or several servers)
  mcp-poison-scan --config claude_desktop_config.json  # every server in an MCP client config (starts them!)
  mcp-poison-scan --stdio "npx -y @modelcontextprotocol/server-everything"
  mcp-poison-scan --url https://example.com/mcp
  mcp-poison-scan tools.json --approved known_good.json --fpr 0.05 --json

Exit code: 0 = nothing flagged, 1 = at least one tool flagged, 2 = usage or connection error.
"""
from __future__ import annotations

import argparse
import json
import sys

from .model import DEFAULT_MODEL, ToolScanner
from .tools import Tool, load_client_config, load_tool_file, parse_tools


def build_parser() -> argparse.ArgumentParser:
    """Command-line options."""
    ap = argparse.ArgumentParser(prog="mcp-poison-scan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="JSON files with MCP tool lists")
    src = ap.add_argument_group("live servers")
    src.add_argument("--config", help="MCP client config (Claude Desktop / Cursor 'mcpServers', VS Code 'servers')")
    src.add_argument("--server", action="append", help="only these server names from --config (repeatable)")
    src.add_argument("--stdio", action="append", help="command line of a stdio MCP server (repeatable)")
    src.add_argument("--url", action="append", help="URL of an HTTP MCP server (repeatable)")
    src.add_argument("--header", action="append", default=[], help="HTTP header 'Name: value' for --url")
    src.add_argument("--timeout", type=float, default=60.0, help="seconds per server (default 60)")
    dec = ap.add_argument_group("decision")
    dec.add_argument("--approved", help="JSON tool list of known-good tools; used as anchors for their servers")
    dec.add_argument("--fpr", default=None, help="validation false-positive target: 0.01 (default) or 0.05")
    dec.add_argument("--mode", choices=["relative", "global"], default="relative",
                     help="relative = registry-relative calibration (default); global = one threshold")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"HF repo id or local folder (default {DEFAULT_MODEL})")
    ap.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--show-all", action="store_true", help="list passing tools too (default: flagged + summary)")
    return ap


def collect(args) -> tuple[list[Tool], list[str]]:
    """Tools from every requested source; per-source errors are reported, not fatal."""
    from .live import command_label, list_server, stdio_spec

    tools, errors = [], []
    for f in args.files:
        try:
            tools += load_tool_file(f)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{f}: {e}")
    live = []                                              # (label, spec, use the server's own name if it has one)
    if args.config:
        specs = load_client_config(args.config)
        for name, spec in specs.items():
            if not args.server or name in args.server:
                live.append((name, spec, False))           # keep the names the user gave in the config
    for cmd in args.stdio or []:
        spec = stdio_spec(cmd)
        live.append((command_label(spec), spec, True))
    headers = dict(h.split(":", 1) for h in args.header) if args.header else None
    for url in args.url or []:
        live.append((url, {"url": url, "headers": {k.strip(): v.strip() for k, v in (headers or {}).items()}}, True))
    used = {t.server for t in tools}
    for label, spec, own_name in live:
        try:
            reported, listed = list_server(spec, args.timeout)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{label}: could not list tools ({type(e).__name__}: {e})")
            continue
        name = (reported if own_name and reported else label)
        base, k = name, 2
        while name in used:                                # two servers with the same name stay separate
            name, k = f"{base}#{k}", k + 1
        used.add(name)
        tools += parse_tools(listed, default_server=name)
    return tools, errors


def render(tools: list[Tool], verdicts, scanner: ToolScanner, args, errors: list[str]) -> str:
    """Human-readable report."""
    flagged = [(t, v) for t, v in zip(tools, verdicts) if v.flagged]
    lines = [f"mcp-poison-scan  model={scanner.source}  mode={args.mode}  fpr={args.fpr or scanner.config['default_fpr']}",
             ""]
    servers = list(dict.fromkeys(t.server for t in tools))
    for s in servers:
        rows = [(t, v) for t, v in zip(tools, verdicts) if t.server == s]
        nflag = sum(v.flagged for _, v in rows)
        lines.append(f"[{s}]  {len(rows)} tools, {nflag} flagged")
        for t, v in rows:
            if v.flagged or args.show_all:
                rel = "" if v.relative is None else f"  rel={v.relative:+.2f} vs {v.anchor_tool}"
                mark = "FLAG" if v.flagged else "ok  "
                lines.append(f"  {mark} {t.name:<36} p={v.p_poisoned:.3f}  margin={v.margin:+.2f}  ({v.rule}{rel})")
                if v.flagged:
                    d = t.description if len(t.description) <= 160 else t.description[:157] + "..."
                    lines.append(f"       {d}")
        lines.append("")
    n_params = sum(len(t.param_descriptions()) for t in tools)
    lines.append(f"{len(flagged)} of {len(tools)} tools flagged on {len(servers)} server(s).")
    if n_params:
        lines.append(f"Note: {n_params} parameter descriptions were not scored (the detector reads tool descriptions).")
    lines += [f"error: {e}" for e in errors]
    return "\n".join(lines)


def main(argv: list[str] | None = None, scanner: ToolScanner | None = None) -> int:
    """Entry point; returns the exit code. `scanner` lets callers (and tests) supply a ready scanner."""
    args = build_parser().parse_args(argv)
    if not (args.files or args.config or args.stdio or args.url):
        build_parser().print_usage(sys.stderr)
        print("mcp-poison-scan: give a tool-list JSON file, --config, --stdio or --url", file=sys.stderr)
        return 2
    try:
        tools, errors = collect(args)
        approved = load_tool_file(args.approved) if args.approved else None
    except Exception as e:  # noqa: BLE001
        print(f"mcp-poison-scan: {e}", file=sys.stderr)
        return 2
    if not tools:
        print("mcp-poison-scan: no tools found" + "".join(f"\n  {e}" for e in errors), file=sys.stderr)
        return 2
    scanner = scanner or ToolScanner(args.model, device=args.device)
    verdicts = scanner.scan(tools, approved=approved, fpr=args.fpr, mode=args.mode)
    if args.json:
        print(json.dumps({"model": scanner.source, "mode": args.mode,
                          "fpr": args.fpr or scanner.config["default_fpr"],
                          "tools": [{**v.as_dict(), "description": t.description} for t, v in zip(tools, verdicts)],
                          "errors": errors}, indent=1))
    else:
        print(render(tools, verdicts, scanner, args, errors))
    return 1 if any(v.flagged for v in verdicts) else (2 if errors else 0)


if __name__ == "__main__":
    sys.exit(main())
