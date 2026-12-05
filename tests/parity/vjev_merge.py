#!/usr/bin/env python3
"""Merge the Vision-Jev LoRA adapter into Qwen3.5 base weights (float32).

PEFT LoRA without DoRA / rsLoRA: W' = W + (alpha / r) * B @ A, computed in float32
from the bf16 base weight. Merged tensors are written as F32 (they are not bf16
representable any more); every other tensor is copied unchanged. The output
directory gets the base config and tokenizer files, so llama.cpp's
convert_hf_to_gguf.py reads it like the base model.

usage: vjev_merge.py BASE_DIR ADAPTER_DIR OUT_DIR
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "base_model.model."


def main() -> None:
    base, adapter, out = (Path(p) for p in sys.argv[1:4])
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("peft_type") != "LORA":
        sys.exit("only plain LoRA is supported")
    scale = cfg["lora_alpha"] / cfg["r"]

    lora = {}
    with safe_open(adapter / "adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            if not k.startswith(PREFIX):
                sys.exit(f"unexpected adapter tensor {k}")
            name, part = k[len(PREFIX):].rsplit(".lora_", 1)
            lora.setdefault(name + ".weight", {})[part.split(".")[0]] = f.get_tensor(k)

    out.mkdir(parents=True, exist_ok=True)
    tensors, used = {}, set()
    for shard in sorted(base.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in lora:
                    a, b = lora[k]["A"], lora[k]["B"]
                    if b.shape[0] != t.shape[0] or a.shape[1] != t.shape[1]:
                        sys.exit(f"shape mismatch for {k}")
                    t = t.float() + scale * (b.float() @ a.float())
                    used.add(k)
                tensors[k] = t.contiguous()
    missing = set(lora) - used
    if missing:
        sys.exit(f"adapter tensors without a base weight: {sorted(missing)[:4]}")
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                 "merges.txt", "chat_template.jinja", "preprocessor_config.json",
                 "video_preprocessor_config.json", "LICENSE"):
        if (base / name).exists():
            shutil.copy(base / name, out / name)
    print(f"merged {len(used)} tensors (scale {scale}), {len(tensors)} total -> {out}")


if __name__ == "__main__":
    main()
