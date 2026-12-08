"""The detector behind the scanner: loads the published checkpoint + scanner_config.json and scores tools."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from .policy import Verdict, decide_server
from .tools import Tool

DEFAULT_MODEL = "aryennam/mcp-poison-detector"


def _fetch(repo_id: str, revision: str | None) -> Path:
    """Local copy of the model: the Hugging Face cache if it is there (silent, offline), else a download (with
    progress bars, once). Set MCP_POISON_SCAN_UPDATE=1 to check the Hub for a newer version."""
    import os

    from huggingface_hub import snapshot_download
    if not os.environ.get("MCP_POISON_SCAN_UPDATE"):
        try:
            from huggingface_hub.utils import disable_progress_bars, enable_progress_bars
            disable_progress_bars()
            try:
                return Path(snapshot_download(repo_id, revision=revision, local_files_only=True))
            finally:
                enable_progress_bars()
        except Exception:  # noqa: BLE001 - not cached yet (or an old hub version): download below
            pass
    print(f"mcp-poison-scan: downloading {repo_id} (~750 MB, once) ...", file=sys.stderr)
    return Path(snapshot_download(repo_id, revision=revision))


class ToolScanner:
    """Scores MCP tools (logit margin, poisoned - benign) and applies the per-server admission policy.

    model: a Hugging Face repo id (downloaded once to the HF cache) or a local folder with the checkpoint and
    scanner_config.json. Use ToolScanner.from_scorer(...) to plug in any scoring function (tests, other models)."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str | None = None, revision: str | None = None,
                 batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(model)
        if not path.is_dir():
            path = _fetch(model, revision)
        try:                                                # no "Loading weights" bar on every scan
            from transformers.utils import logging as hf_logging
            hf_logging.disable_progress_bar()
        except Exception:  # noqa: BLE001
            pass
        self.config = json.loads((path / "scanner_config.json").read_text())
        self.torch, self.batch_size = torch, batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        self._score = self._model_margins
        self.source = str(model)

    @classmethod
    def from_scorer(cls, scorer, config: dict, source: str = "custom") -> "ToolScanner":
        """Scanner around scorer(list[str]) -> list[float] margins and a scanner_config dict (no model load)."""
        self = cls.__new__(cls)
        self.config, self._score, self.source = config, scorer, source
        return self

    def _model_margins(self, texts: list[str]) -> list[float]:
        """Logit margins from the transformer, in batches."""
        torch, out = self.torch, []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i:i + self.batch_size], truncation=True, max_length=int(self.config["max_len"]),
                               padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float()
                out += (logits[:, 1] - logits[:, 0]).tolist()
        return out

    def margins(self, tools: list[Tool]) -> list[float]:
        """Clipped logit margin for each tool (same clipping as the calibration in the report)."""
        clip = float(self.config.get("clip", math.log((1 - 1e-7) / 1e-7)))
        return [max(-clip, min(clip, float(m))) for m in (self._score([t.text() for t in tools]) if tools else [])]

    def thresholds(self, fpr: str | float | None = None) -> tuple[float, float]:
        """(global, approved-only relative) thresholds at a validation false-positive rate ("0.01" or "0.05")."""
        key = f"{float(fpr or self.config['default_fpr']):g}"
        if key not in self.config["thresholds"]:
            raise ValueError(f"no thresholds for FPR {key}; available: {sorted(self.config['thresholds'])}")
        t = self.config["thresholds"][key]
        return float(t["global"]), float(t["approved"])

    def scan(self, tools: list[Tool], approved: list[Tool] | None = None, fpr: str | float | None = None,
             mode: str = "relative") -> list[Verdict]:
        """Verdicts for every tool, decided per server; `approved` = known-good tools (any server) used as anchors."""
        t_global, t_rel = self.thresholds(fpr)
        ms = self.margins(list(tools) + list(approved or []))
        tool_ms, appr_ms = ms[:len(tools)], ms[len(tools):]
        by_server, appr = defaultdict(list), defaultdict(list)
        for i, t in enumerate(tools):
            by_server[t.server].append(i)
        for t, m in zip(approved or [], appr_ms):
            appr[t.server].append((t.name, m))
        out: list[Verdict | None] = [None] * len(tools)
        for server, idx in by_server.items():
            vs = decide_server(server, [(tools[i].name, tool_ms[i]) for i in idx], t_global, t_rel,
                               approved=appr.get(server), mode=mode)
            for i, v in zip(idx, vs):
                out[i] = v
        return out
