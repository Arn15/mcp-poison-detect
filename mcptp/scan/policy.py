"""Admission decision for one server's tools (pure; no model needed).

Registry-relative calibration (report, Sec. 4.5): a tool is suspicious when it looks more poisoned than every tool
already *approved* on the same server, r(c) = m(c) - max_{t in approved} m(t) >= tau_r. Approved-only anchors
(Sec. 5.6) keep a poisoned tool that slipped in earlier from raising the bar for later ones.

Scanning a whole server at once, the approved set is not known yet, so it is estimated as a fixed point:
  * candidate anchors = tools the detector itself scores as benign (margin < 0), plus known-good tools passed in
    `approved` (e.g. from an earlier scan, never removed);
  * every tool is compared with the highest *other* anchor on its server (same-name tools excluded), exactly the
    report's rule r(c) = m(c) - max m(t);
  * anchors that get flagged are removed and the comparison is repeated until nothing changes.
So poisoned tools can never vouch for each other (they are not anchors), and a tool that slipped under margin 0 is
still judged against the others and dropped as an anchor once flagged. A tool with no other anchor on its server is
judged by the global threshold (as in the report).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass
class Verdict:
    """Decision for one tool."""
    server: str
    name: str
    margin: float              # detector logit margin (poisoned - benign), clipped
    p_poisoned: float          # sigmoid(margin)
    flagged: bool
    rule: str                  # "relative" | "global"
    relative: float | None     # margin - anchor (None for the global rule)
    anchor_tool: str | None    # approved tool that set the anchor
    threshold: float           # threshold the score was compared with

    def as_dict(self) -> dict:
        """JSON-friendly dict."""
        return asdict(self)


def sigmoid(x: float) -> float:
    """Logistic function, overflow-safe."""
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def decide_server(server: str, tools: list[tuple[str, float]], t_global: float, t_rel: float,
                  approved: list[tuple[str, float]] | None = None, mode: str = "relative") -> list[Verdict]:
    """Verdicts for one server. tools: (name, margin) to decide; approved: (name, margin) of known-good tools.

    mode="relative" (default, the final system) or "global" (one threshold for every tool, no calibration)."""
    V = lambda n, m, f, rule, rel, anc, thr: Verdict(server, n, m, sigmoid(m), bool(f), rule, rel, anc, thr)
    if mode == "global":
        return [V(n, m, m >= t_global, "global", None, None, t_global) for n, m in tools]
    ext = list(approved or [])
    cand = {i for i, (_, m) in enumerate(tools) if m < 0}      # anchors the model itself calls benign
    while True:
        out = []
        for i, (n, m) in enumerate(tools):
            pool = [tools[j] for j in cand if j != i and tools[j][0] != n] + [a for a in ext if a[0] != n]
            if not pool:
                out.append(V(n, m, m >= t_global, "global", None, None, t_global))
                continue
            an, am = max(pool, key=lambda x: x[1])
            rel = m - am
            out.append(V(n, m, rel >= t_rel, "relative", rel, an, t_rel))
        keep = {i for i in cand if not out[i].flagged}
        if keep == cand:
            return out
        cand = keep
