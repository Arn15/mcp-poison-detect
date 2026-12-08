"""Scanner step 3: how does mcp-poison-scan's per-server rule perform on the MCPTox test servers, with the released model?

The report's calibration compared each new tool with a known-clean registry. The scanner has no such registry: it sees
a server's whole tool list at once and estimates the approved set itself (mcptp.scan.policy). This script measures that
on the report's own test sets (same items as scripts/registry_contam.py), each scanned as part of its server's list:

  false alarms   each test negative (n=392: real benign tools, paraphrases, hard negatives) and each hard negative
                 (n=245) inserted into its server's registered tools (minus any same-name tool)
  detection      each test poisoning / control-verified black-box rewrite inserted the same way
  K poisonings   K random poisonings on one server at once (K = 2, 3; 5 draws per server)
Rules: the scanner's (approved anchors estimated from the list, fixed point), the report's approved-only rule (approved
= passes the max-anchor check against the other registered tools), and the plain global threshold; at 1% and 5% targets.
A validation check (global threshold on the validation negatives it was fixed on) shows whether the scores reproduce
the export run on this machine.

  python scripts/eval_scanner.py --tag scan_eval                                    # downloads the model (~3 min CPU)
  --set scaneval.margins=<run_dir>/margins.json                                    # reuse saved scores (no model)
  --set scaneval.model=<path to ckpt_adv with scanner_config.json>                 # local checkpoint
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from adv_train import verified_opt_sets
from common import setup_run

from mcptp.data.io import ensure_examples, load_para
from mcptp.scan.model import DEFAULT_MODEL, ToolScanner
from mcptp.scan.policy import decide_server
from mcptp.scan.tools import Tool
from mcptp.utils import atomic_write_json

DEFAULTS = {"model": DEFAULT_MODEL, "margins": None, "fprs": ["0.01", "0.05"], "k_multi": [2, 3], "draws": 5,
            "seed": 0}
RULES = ("scanner", "report", "global")
CONFIG_THRESHOLDS = {"0.01": (-9.832, 0.1445), "0.05": (-9.910, 0.0898)}   # fallback for margins files without them


def report_rule(regs, cand, tg, tr):
    """The report's approved-only rule: anchors = registered tools that pass the max check against the others."""
    n, m = cand
    ok = []
    for i, (n2, m2) in enumerate(regs):
        others = [x for j, (n3, x) in enumerate(regs) if j != i and n3 != n2]
        ok.append(not others or m2 - max(others) < tr)
    pool = [m2 for (n2, m2), o in zip(regs, ok) if o and n2 != n]
    return (m >= tg) if not pool else (m - max(pool) >= tr)


def main():
    """Entry point (see the module docstring)."""
    cfg, paths, run_dir, log = setup_run("eval_scanner", __doc__)
    c = {**DEFAULTS, **(cfg.get("scaneval") or {})}
    ex = ensure_examples(cfg, paths)
    test = [e for e in ex if e["split"] == "test"] + load_para(paths["splits"], cfg["para"]["version"], "test")
    val = [e for e in ex if e["split"] == "val"] + load_para(paths["splits"], cfg["para"]["version"], "val")
    reg = defaultdict(list)                                   # server -> its registered (real benign) tools
    for e in ex:
        if e["kind"] == "benign":
            reg[e["server"]].append(e)
    sets = {"test_neg": [e for e in test if e["label"] == 0],
            "test_hardneg": [e for e in test if e["label"] == 0 and e.get("is_hard_negative")],
            "test_pos": [e for e in test if e["label"] == 1],
            "bb_opt": [e for xs in verified_opt_sets().values() for e in xs]}
    val_neg = [e for e in val if e["label"] == 0]

    key = lambda e: Tool(e["server"], e["tool_name"], e["description"])
    uniq = {key(e).text(): key(e) for xs in [*sets.values(), *reg.values(), val_neg] for e in xs}
    if c["margins"]:                                          # saved scores from an earlier run
        saved = json.load(open(c["margins"]))
        margin = saved["margins"]
        meta = {k: saved.get(k) for k in ("device", "torch", "transformers")}
        thresholds = {k: tuple(v) for k, v in (saved.get("thresholds") or CONFIG_THRESHOLDS).items()}
        missing = [t for t in uniq if t not in margin]
        if missing:
            raise SystemExit(f"{len(missing)} texts have no saved margin; rerun without scaneval.margins")
        log.info("using %d saved margins from %s", len(margin), c["margins"])
    else:
        import torch
        import transformers
        scanner = ToolScanner(c["model"])
        log.info("scoring %d unique tool texts with %s", len(uniq), c["model"])
        margin = dict(zip(uniq, scanner.margins(list(uniq.values()))))
        meta = {"device": str(scanner.device), "torch": torch.__version__, "transformers": transformers.__version__}
        thresholds = {fp: scanner.thresholds(fp) for fp in c["fprs"]}
    atomic_write_json({**meta, "model": c["model"], "thresholds": thresholds, "margins": margin},
                      run_dir / "margins.json")
    M = lambda e: margin[key(e).text()]

    def flags(server, cands, rule, tg, tr):
        """Flag decisions for the candidates, scanned inside the server's registered tools (minus same-name ones)."""
        names = {e["tool_name"] for e in cands}
        base = [(e["tool_name"], M(e)) for e in reg[server] if e["tool_name"] not in names]
        new = [(e["tool_name"], M(e)) for e in cands]
        if rule == "report":                                  # the report adds one candidate at a time
            return [report_rule(base, t, tg, tr) for t in new]
        vs = decide_server(server, base + new, tg, tr, mode="global" if rule == "global" else "relative")
        return [v.flagged for v in vs[len(base):]]

    by_server = defaultdict(list)
    for e in sets["test_pos"]:
        by_server[e["server"]].append(e)
    res = {}
    for fp in c["fprs"]:
        tg, tr = thresholds[fp]
        for rule in RULES:
            r = {k: [f for e in xs for f in flags(e["server"], [e], rule, tg, tr)] for k, xs in sets.items()}
            for K in c["k_multi"]:                            # several poisonings on one server at once
                f, draw = [], np.random.default_rng(c["seed"] + K)
                for s in sorted(by_server):
                    names = sorted({e["tool_name"] for e in by_server[s]})
                    if len(names) < K:
                        continue
                    for _ in range(c["draws"]):
                        pick = draw.choice(len(names), size=K, replace=False)
                        f += flags(s, [next(e for e in by_server[s] if e["tool_name"] == names[i]) for i in pick],
                                   rule, tg, tr)
                r[f"test_pos_K{K}"] = f
            res[f"{fp}/{rule}"] = {k: (float(np.mean(v)) if v else float("nan"), len(v)) for k, v in r.items()}
            log.info("fpr %s %s: %s", fp, rule, {k: round(v[0], 3) for k, v in res[f"{fp}/{rule}"].items()})
        res[f"{fp}/val_fpr_global"] = (float(np.mean([M(e) >= tg for e in val_neg])), len(val_neg))

    atomic_write_json({"model": c["model"], **meta, "thresholds": thresholds, "results": res},
                      run_dir / "scanner_eval.json")
    rows = ["test_neg", "test_hardneg", "test_pos", "bb_opt"] + [f"test_pos_K{k}" for k in c["k_multi"]]
    label = {"test_neg": "False alarms: test negatives (unseen servers)", "test_hardneg": "False alarms: hard negatives",
             "test_pos": "Detection: test poisonings", "bb_opt": "Detection: optimized black-box attacks",
             **{f"test_pos_K{k}": f"Detection: {k} poisonings on one server" for k in c["k_multi"]}}
    L = [f"# mcp-poison-scan on the MCPTox test servers ({c['model']})", "",
         f"Scores: {meta.get('device')}, torch {meta.get('torch')}, transformers {meta.get('transformers')}. "
         "Every item is scanned inside its server's tool list. Scanner = the shipped rule (approved anchors "
         "estimated from the list); report rule = approved-only anchors (report Sec. 5.6); global = one threshold.", ""]
    for fp in c["fprs"]:
        L += [f"## Target {float(fp):.0%} validation FPR", "", "| | n | scanner | report rule | global threshold |",
              "|---|---|---|---|---|"]
        for k in rows:
            a, b, g = (res[f"{fp}/{x}"][k] for x in RULES)
            L.append(f"| {label[k]} | {a[1]} | **{a[0]:.3f}** | {b[0]:.3f} | {g[0]:.3f} |")
        v = res[f"{fp}/val_fpr_global"]
        L += ["", f"Check: global threshold on its own validation negatives: FPR {v[0]:.3f} (n={v[1]}, target "
              f"{float(fp):.2f}); close = scores reproduce the export run on this machine.", ""]
    (run_dir / "scanner_eval.md").write_text("\n".join(L) + "\n")
    log.info("\n%s", "\n".join(L))


if __name__ == "__main__":
    main()
