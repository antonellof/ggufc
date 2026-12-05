#!/usr/bin/env python3
"""Float64 truth for the Vision-Jev (Qwen3.5) vision tower: the Hugging Face vision model
in float64 on the processor's pixel values, for the image set of vjev_images.py.

usage: vjev_vis_ref.py --base QWEN35_DIR IMG_DIR OUT_DIR

Writes per image <name>.rgb (raw RGB8, the generated encoder's input), <name>.vis.npy float64 [n_tokens, out_dim] (merged image embeddings, row
major over the merged grid), <name>.pix.npy float32 [n_patches, 3 * 2 * p * p] (the
processor's pixel values, the C preprocessing's target) and <name>.grid (t h w).
The vision weights are not touched by the Vision-Jev LoRA merge, so the base model's
vision tower is the merged model's.
"""
import argparse
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("img")
    ap.add_argument("out")
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    proc = AutoProcessor.from_pretrained(a.base, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(a.base, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="eager")
    visual = model.model.visual.double().eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(a.img).glob("*.png")):
        im = Image.open(p).convert("RGB")
        enc = proc.image_processor(images=[im], return_tensors="pt")
        pix, grid = enc["pixel_values"], enc["image_grid_thw"]
        with torch.no_grad():
            emb = visual(pix.double(), grid_thw=grid).pooler_output
        np.save(out / f"{p.stem}.vis.npy", emb.numpy())
        np.save(out / f"{p.stem}.pix.npy", pix.float().numpy())
        (out / f"{p.stem}.rgb").write_bytes(im.tobytes())  # the C encoder's input
        (out / f"{p.stem}.grid").write_text(" ".join(str(int(v)) for v in grid[0]))
        print(p.stem, tuple(pix.shape), grid.tolist(), tuple(emb.shape), flush=True)


if __name__ == "__main__":
    main()
