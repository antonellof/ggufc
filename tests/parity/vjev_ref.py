#!/usr/bin/env python3
"""Vision-Jev reference: the project's own feature extractor, heads and calibration,
on CPU in float32 or float64 (no bf16 autocast), for parity checks.

usage:
  vjev_ref.py --repo VISION_JEV_SRC --base QWEN35_DIR --adapter VJEV_0.8B_DIR \
              --samples set.jsonl --out DIR [--merged MERGED_DIR]

Without --merged: base model + PEFT adapter, exactly as the project's showcase adapter
(FeatureExtractor reads model.base_model.model.model). With --merged: the merged weights
(vjev_merge.py) as a plain model, the same prompt and readout. Writes per sample
<id>.npz: q [D], cand [K, D] (if options), logits, probs, input_ids.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merged")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"],
                    help="float64: the truth for the generated code's gates")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo).resolve()))
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from vision_jev.train.rlcd import DecisionHeads, FeatureExtractor, calibrated_probabilities

    torch.manual_seed(0)
    dtype = getattr(torch, a.dtype)
    adapter = Path(a.adapter)
    cfg = json.loads((adapter / "rlcd_config.json").read_text())
    temps = json.loads((adapter / "temperatures.json").read_text())
    processor = AutoProcessor.from_pretrained(a.base, local_files_only=True)
    processor.tokenizer.padding_side = "right"
    if a.merged:
        model = AutoModelForMultimodalLM.from_pretrained(a.merged, local_files_only=True,
                                                         dtype=dtype).eval()

        class Wrap:  # FeatureExtractor reads model.base_model.model.model
            pass
        w = Wrap()
        w.base_model = Wrap()
        w.base_model.model = model
        w.get_input_embeddings = model.get_input_embeddings
        holder = w
    else:
        base = AutoModelForMultimodalLM.from_pretrained(a.base, local_files_only=True,
                                                        dtype=dtype)
        model = PeftModel.from_pretrained(base, adapter).eval()
        holder = model
    hidden = int(model.config.text_config.hidden_size)
    heads = DecisionHeads(hidden, int(cfg.get("head_width", 256)),
                          int(cfg.get("head_attention_heads", 4)))
    heads.load_state_dict(load_file(adapter / "decision_heads.safetensors"))
    heads = heads.to(dtype).eval()
    ext = FeatureExtractor(holder, processor, cfg, torch.device("cpu"))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    samples_path = Path(a.samples)
    for line in samples_path.read_text().splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        if s.get("image"):
            s["image"] = str((samples_path.parent / s["image"]).resolve())
        if (out / f"{s['id']}.npz").exists():  # resumable: keep finished samples
            continue
        task = s["task_type"]
        head_task = task if task in ("noul", "score") else "choice"
        with torch.no_grad():
            q, cand, mask = ext(s)
            logits, _ = heads(head_task, q, cand, mask)
            probs = calibrated_probabilities(head_task, logits, float(temps[head_task]))
        rec = {"q": q[0].double().numpy(), "logits": logits.double().numpy().reshape(-1),
               "probs": probs.double().numpy().reshape(-1)}
        if cand is not None:
            rec["cand"] = cand[0].double().numpy()
        np.savez(out / f"{s['id']}.npz", **rec)
        best = int(np.argmax(rec["probs"])) if head_task != "noul" else int(rec["probs"][0] >= 0.5)
        print(s["id"], head_task, np.round(rec["probs"], 4).tolist(), "best", best, flush=True)


if __name__ == "__main__":
    main()
