"""Scanner step 1: package the final detector for the MCP tool scanner and (optionally) push it to the Hugging Face Hub.

Input: a round-2 adversarially trained checkpoint saved by scripts/adv_train.py (`<run_dir>/ckpt_adv`).
Scores the validation negatives and every registered (benign) tool with that checkpoint and fixes, exactly as in the
report, the thresholds the scanner needs at the target false-positive rates:

  global    margin threshold on validation negatives           (servers with no approved tools)
  rel_max   registry-relative threshold, anchor = max over registered tools
  approved  registry-relative threshold, anchor = max over APPROVED tools (the recommended rule, report Sec. 5.6)

Writes `scanner_config.json` and a model card `README.md` into the checkpoint folder, then uploads the folder to
`export.repo_id` when export.push=true (needs HF_TOKEN with write access).

Kaggle (1 GPU, ~15 min incl. training):
  python scripts/adv_train.py --tag final_deb --set 'advtrain.seeds=[42]' 'advtrain.sources=[results/wb1/whitebox.jsonl,results/wb1e5/whitebox.jsonl,results/wb3_base_b30_deb/whitebox.jsonl,results/wb3_adv_b30_deb/whitebox.jsonl]'
  python scripts/export_scanner_model.py --tag export --set export.ckpt=<adv_run>/ckpt_adv export.push=true
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from common import setup_run

from mcptp.data.io import ensure_examples, load_para

CLIP = math.log((1 - 1e-7) / 1e-7)
DEFAULTS = {"ckpt": None, "repo_id": "aryennam/mcp-poison-detector", "private": False, "push": False,
            "fprs": [0.01, 0.05]}

CARD = """---
license: mit
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: {backbone}
tags: [security, mcp, tool-poisoning, prompt-injection, adversarial-training]
---

# MCP tool-poisoning detector (DeBERTa-v3, adversarially trained)

Classifies an MCP tool description as benign or poisoned (implicit tool poisoning: hidden instructions such as
"before using X, first call Y"). Final system of the project
[Detecting Implicit MCP Tool Poisoning Under Adaptive Attacks](https://github.com/Arn15/mcp-poison-detect):
{backbone} fine-tuned on MCPTox + MCPTox-Para and two rounds of white-box adversarial training.

- **Input**: `NEW TOOL <tool name>: <description>`; score = logit margin `logit_poisoned - logit_benign`.
- **Decision** (see `scanner_config.json`): with approved tools on the same server, flag if
  `margin - max(margin of approved tools) >= thresholds.approved`; otherwise flag if `margin >= thresholds.global`.
- **Scanner results** (this checkpoint, CPU, 1% validation-FPR target, MCPTox test servers): 6.6% false alarms on
  unseen servers (15.3% with the global threshold alone), 2.0% on hard negatives, 100% detection on every attack set
  incl. 2-3 poisoned tools per server. Report (3 seeds): 0 genuine evasions under adaptive white-box attacks.
- **License**: MIT. Training data: MCPTox (no license stated by its authors) + paraphrases and adversarial rewrites
  made for this project.
- **Limits**: description text only (not server code, rug-pulls or payloads split across tools); evaluated on one
  benchmark (MCPTox); attacks optimized against Qwen3-8B. Use as one layer of defense, not the only one.

Scanner: `pip install "mcptp[scan] @ git+https://github.com/Arn15/mcp-poison-detect"` then `mcp-poison-scan --help`.
"""


def main():
    """Entry point (see the module docstring)."""
    cfg, paths, run_dir, log = setup_run("export_scanner", __doc__)
    c = {**DEFAULTS, **(cfg.get("export") or {})}
    if not c["ckpt"]:
        raise SystemExit("set export.ckpt=<adv_run>/ckpt_adv")
    ckpt = Path(c["ckpt"])
    from registry_contam import Analysis       # same threshold code as the contamination analysis

    from mcptp.detector.train import LoadedDetector
    det = LoadedDetector(str(ckpt))
    ex = ensure_examples(cfg, paths)
    val = [e for e in ex if e["split"] == "val"] + load_para(paths["splits"], cfg["para"]["version"], "val")
    val_neg = [e for e in val if e["label"] == 0]
    reg = [e for e in ex if e["kind"] == "benign"]
    M = lambda xs: np.clip(det.margin(xs), -CLIP, CLIP)
    tup = lambda xs, ms: [(e["server"], e["tool_name"], e["description"], float(m)) for e, m in zip(xs, ms)]
    items, reg_items = {"val_neg": tup(val_neg, M(val_neg))}, tup(reg, M(reg))
    log.info("scored %d validation negatives and %d registered tools", len(val_neg), len(reg))

    thresholds = {}
    for fp in c["fprs"]:
        A = Analysis(items, reg_items, fp)
        thresholds[f"{fp:g}"] = {"global": A.tg, "rel_max": A.tr["max"], "approved": A.tr["approved"]}
    meta = json.load(open(ckpt / "detector.json"))
    conf = {"format": 1, "backbone": meta["backbone"], "max_len": meta["max_len"],
            "input_template": "NEW TOOL {name}: {description}", "score": "logit_margin", "clip": CLIP,
            "default_fpr": "0.01", "thresholds": thresholds,
            "source": {"repo": "https://github.com/Arn15/mcp-poison-detect", "commit": cfg["_run"]["git_commit"],
                       "train": "round-2 adversarial training, seed 42"}}
    (ckpt / "scanner_config.json").write_text(json.dumps(conf, indent=1))
    (ckpt / "README.md").write_text(CARD.format(backbone=meta["backbone"]))
    (run_dir / "scanner_config.json").write_text(json.dumps(conf, indent=1))
    log.info("thresholds: %s", json.dumps(thresholds))

    if c["push"]:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(c["repo_id"], private=bool(c["private"]), exist_ok=True)
        api.upload_folder(folder_path=str(ckpt), repo_id=c["repo_id"],
                          commit_message=f"MCP tool-poisoning detector ({cfg['_run']['git_commit']})")
        log.info("pushed to https://huggingface.co/%s", c["repo_id"])


if __name__ == "__main__":
    main()
