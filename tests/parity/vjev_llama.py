#!/usr/bin/env python3
"""Run llama_vjev (llama.cpp reference) on a Vision-Jev decision set and compare its
question vectors with vjev_ref.py's.

usage: vjev_llama.py --base QWEN35_DIR --repo VISION_JEV_SRC --samples set.jsonl \
                     --model m.gguf --mmproj mm.gguf --out DIR [--ref REF_DIR] [--threads N]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

MARKER = "<__media__>"


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("base", "repo", "samples", "model", "mmproj", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--ref")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo).resolve()))
    from transformers import AutoProcessor
    from vision_jev.train.sft import conversation

    proc = AutoProcessor.from_pretrained(a.base, local_files_only=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = Path(a.samples)
    exe = Path(__file__).with_name("llama_vjev")
    worst = 0.0
    for line in sp.read_text().splitlines():
        s = json.loads(line)
        img = str((sp.parent / s["image"]).resolve()) if s.get("image") else "-"
        if s.get("image"):
            s["image"] = img
        text = proc.apply_chat_template(conversation(s, include_answer=False), tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
        block = "<|vision_start|><|image_pad|><|vision_end|>"
        if img != "-":
            if text.count(block) != 1:
                sys.exit(f"{s['id']}: unexpected image block layout")
            text = text.replace(block, MARKER)
        (out / f"{s['id']}.prompt").write_text(text)
        subprocess.run([str(exe), a.model, a.mmproj, str(out / f"{s['id']}.prompt"), img,
                        str(out / s["id"]), str(a.threads)], check=True, stderr=subprocess.DEVNULL)
        q = np.fromfile(out / f"{s['id']}.q", dtype=np.float32).astype(np.float64)
        ms = (out / f"{s['id']}.ms").read_text().split()
        msg = f"{s['id']}: encode+eval {ms[3]} ms"
        if a.ref:
            r = np.load(Path(a.ref) / f"{s['id']}.npz")["q"]
            d = float(np.abs(q - r).max())
            worst = max(worst, d)
            msg += f"  q max_abs vs ref {d:.3e} (|q| {np.abs(r).max():.2f})"
        print(msg, flush=True)
    if a.ref:
        print(f"worst q max_abs {worst:.3e}")


if __name__ == "__main__":
    main()
