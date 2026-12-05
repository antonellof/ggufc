#!/usr/bin/env python3
"""Write Vision-Jev's decision heads as a small GGUF for `ggufc convert --decide`.

usage: PYTHONPATH=<llama.cpp>/gguf-py vjev_heads.py <vision-jev adapter dir> <out.gguf>

Reads decision_heads.safetensors and temperatures.json from the adapter directory and
writes architecture "vjev_heads" with the noul head (LayerNorm, Linear 1024 -> width,
GELU, Linear width -> 1) as F32 tensors, its calibration temperature (F64) and the
system prompt the heads were trained with. The choice and score heads are not written
(the generated runtime has only the noul head so far).
"""
import json
import sys
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

SYSTEM_PROMPT = "You are Vision-Jev. Read the visual evidence and return only the requested compact JSON."
NOUL = {
    "noul.net.0.weight": "noul.ln.weight",
    "noul.net.0.bias": "noul.ln.bias",
    "noul.net.1.weight": "noul.fc1.weight",
    "noul.net.1.bias": "noul.fc1.bias",
    "noul.net.3.weight": "noul.fc2.weight",
    "noul.net.3.bias": "noul.fc2.bias",
}


def main() -> None:
    src, out = Path(sys.argv[1]), sys.argv[2]
    heads = load_file(src / "decision_heads.safetensors")
    temps = json.loads((src / "temperatures.json").read_text())
    w = gguf.GGUFWriter(out, "vjev_heads")
    w.add_name("Vision-Jev decision heads")
    w.add_float64("vjev_heads.noul.temperature", float(temps["noul"]))
    w.add_float32("vjev_heads.noul.layer_norm_epsilon", 1e-5)  # torch.nn.LayerNorm default
    w.add_string("vjev_heads.system_prompt", SYSTEM_PROMPT)
    for k, name in NOUL.items():
        t = heads[k]
        if t.dtype != np.float32:
            sys.exit(f"{k}: expected float32, found {t.dtype}")
        w.add_tensor(name, np.ascontiguousarray(t))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out}: noul head, temperature {temps['noul']}")


if __name__ == "__main__":
    main()
