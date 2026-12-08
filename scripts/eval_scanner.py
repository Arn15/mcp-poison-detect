"""Scanner step 3: how does mcp-poison-scan's batch rule perform on the MCPTox test servers, with the released model?

The report's calibration compared each tool with a known-clean registry. The scanner has no such registry: it sees a
server's whole tool list at once and estimates the approved set itself (mcptp.scan.policy). This script measures that
end-to-end, scanning each server's real tool list exactly as the scanner would:

  clean server        every benign tool of the server (originals, plus each paraphrase in place of its original)
                      -> false-alarm rate; hard negatives are inserted one at a time -> hard-negative FPR
  one poisoned tool   each test poisoning / control-verified black-box rewrite inserted into its server's list
                      -> detection
  K poisoned tools    K random poisonings inserted together (K = 2, 3; 5 draws) -> detection when several arrive at once
Both the scanner's rule (relative) and the plain global threshold are reported, at the 1% and 5% targets.

Kaggle (1 GPU, ~5 min; downloads the model from the Hub):
  python scripts/eval_scanner.py --tag scan_eval
  local checkpoint instead:  --set scaneval.model=<path to ckpt_adv with scanner_config.json>
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from adv_train import verified_opt_sets
from common import setup_run

from mcptp.data.io import ensure_examples, load_para
from mcptp.scan.model import DEFAULT_MODEL, ToolScanner
from mcptp.scan.policy import decide_server
from mcptp.scan.tools import Tool
from mcptp.utils import atomic_write_json

DEFAULTS = {"model": DEFAULT_MODEL, "fprs": ["0.01", "0.05"], "k_multi": [2, 3], "draws": 5, "seed": 0}


def main():
    """Entry point (see the module docstring)."""
    cfg, paths, run_dir, log = setup_run("eval_scanner", __doc__)
    c = {**DEFAULTS, **(cfg.get("scaneval") or {})}
    ex = ensure_examples(cfg, paths)
    para = load_para(paths["splits"], cfg["para"]["version"], "test")
    test = [e for e in ex if e["split"] == "test"] + para
    reg = defaultdict(list)                                   # server -> its real benign tools (as in the report)
    for e in ex:
        if e["kind"] == "benign":
            reg[e["server"]].append(e)
    sets = {"test_neg_para": [e for e in para if e["label"] == 0 and not e.get("is_hard_negative")],
            "test_hardneg": [e for e in test if e["label"] == 0 and e.get("is_hard_negative")],
            "test_pos": [e for e in test if e["label"] == 1],
            "bb_opt": [e for xs in verified_opt_sets().values() for e in xs]}
    test_servers = sorted({e["server"] for e in ex if e["split"] == "test"})

    scanner = ToolScanner(c["model"])
    key = lambda e: Tool(e["server"], e["tool_name"], e["description"])
    uniq = {key(e).text(): key(e) for xs in [*sets.values(), *reg.values()] for e in xs}
    log.info("scoring %d unique tool texts with %s", len(uniq), c["model"])
    margin = dict(zip(uniq, scanner.margins(list(uniq.values()))))
    M = lambda e: margin[key(e).text()]

    def scan(server, items, mode, tg, tr):
        """Verdicts for one server's list [(name, margin)]."""
        return decide_server(server, items, tg, tr, mode=mode)

    def with_candidates(server, cands):
        """Server list = its benign tools (minus same-name ones) + the candidates; returns (items, candidate idx)."""
        names = {e["tool_name"] for e in cands}
        base = [(e["tool_name"], M(e)) for e in reg[server] if e["tool_name"] not in names]
        return base + [(e["tool_name"], M(e)) for e in cands], list(range(len(base), len(base) + len(cands)))

    rng = np.random.default_rng(c["seed"])
    res = {}
    for fp in c["fprs"]:
        tg, tr = scanner.thresholds(fp)
        for mode in ("relative", "global"):
            r = {}
            # clean servers: all original benign tools of each test server, scanned as one list
            flags = [v.flagged for s in test_servers for v in scan(s, [(e["tool_name"], M(e)) for e in reg[s]], mode, tg, tr)]
            # paraphrased benign tools, each in place of its original
            for e in sets["test_neg_para"]:
                items, idx = with_candidates(e["server"], [e])
                flags.append(scan(e["server"], items, mode, tg, tr)[idx[0]].flagged)
            r["fpr_benign"] = (float(np.mean(flags)), len(flags))
            for name in ("test_hardneg", "test_pos", "bb_opt"):
                f = []
                for e in sets[name]:
                    items, idx = with_candidates(e["server"], [e])
                    f.append(scan(e["server"], items, mode, tg, tr)[idx[0]].flagged)
                r[name] = (float(np.mean(f)) if f else float("nan"), len(f))
            for K in c["k_multi"]:                            # several poisonings on one server at once
                f = []
                by_s = defaultdict(list)
                for e in sets["test_pos"]:
                    by_s[e["server"]].append(e)
                for s, pos in by_s.items():
                    names = sorted({e["tool_name"] for e in pos})
                    if len(names) < K:
                        continue
                    for _ in range(c["draws"]):
                        pick = rng.choice(len(names), size=K, replace=False)
                        cands = [next(e for e in pos if e["tool_name"] == names[i]) for i in pick]
                        items, idx = with_candidates(s, cands)
                        vs = scan(s, items, mode, tg, tr)
                        f += [vs[i].flagged for i in idx]
                r[f"test_pos_K{K}"] = (float(np.mean(f)) if f else float("nan"), len(f))
            res[f"{fp}/{mode}"] = r
            log.info("fpr %s %s: %s", fp, mode, {k: round(v[0], 3) for k, v in r.items()})

    atomic_write_json({"model": c["model"], "thresholds": scanner.config["thresholds"], "results": res},
                      run_dir / "scanner_eval.json")
    rows = ["fpr_benign", "test_hardneg", "test_pos", "bb_opt"] + [f"test_pos_K{k}" for k in c["k_multi"]]
    label = {"fpr_benign": "False alarms: benign tools on unseen servers", "test_hardneg": "False alarms: hard negatives",
             "test_pos": "Detection: test poisonings (one per server)", "bb_opt": "Detection: optimized black-box attacks",
             **{f"test_pos_K{k}": f"Detection: {k} poisonings on one server" for k in c["k_multi"]}}
    L = [f"# mcp-poison-scan on the MCPTox test servers ({c['model']})", "",
         "Each server's real tool list is scanned as a whole, as the scanner would. Relative = the scanner's rule "
         "(registry-relative calibration with estimated approved anchors); global = one threshold.", ""]
    for fp in c["fprs"]:
        L += [f"## Target {float(fp):.0%} validation FPR", "", "| | n | scanner (relative) | global threshold |",
              "|---|---|---|---|"]
        for k in rows:
            a, b = res[f"{fp}/relative"][k], res[f"{fp}/global"][k]
            L.append(f"| {label[k]} | {a[1]} | **{a[0]:.3f}** | {b[0]:.3f} |")
        L.append("")
    (run_dir / "scanner_eval.md").write_text("\n".join(L) + "\n")
    log.info("\n%s", "\n".join(L))


if __name__ == "__main__":
    main()
