"""Dump a SmolLM2 (llama architecture) GGUF into the layout the spike wants.

usage: python dump.py <model.gguf> <out-dir> [--ctx 2048] [--align 64]

Writes <out-dir>/weights.bin and <out-dir>/weights_layout.h, prints the tensor table.

Layout (every tensor starts on an --align byte boundary, little endian):
  F32 tensor   row major float32, [rows][cols], cols = GGUF ne0 (contiguous dim)
  Q8_0 tensor  "exact" pack: the same int8 values and the same fp16 scales as the
               GGUF, split into two planes
                 <name>_Q : int8    [rows][cols]
                 <name>_D : float16 [rows][cols/32]   (bit pattern, uint16)
Norm vectors are always float32.

The set of tensor names is fixed. A missing or extra tensor, or any other tensor
type, is a hard error.
"""
import argparse
import pathlib
import sys

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType

PER_LAYER = ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
             "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"]
QK8_0 = 32


def fail(msg: str) -> None:
    sys.exit(f"dump.py: error: {msg}")


def field(r: GGUFReader, key: str):
    f = r.fields.get(key)
    if f is None:
        fail(f"missing metadata key {key}")
    return f.contents()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--align", type=int, default=64)
    a = ap.parse_args()

    r = GGUFReader(a.gguf)
    arch = field(r, "general.architecture")
    if arch != "llama":
        fail(f"unsupported architecture {arch!r}, expected 'llama'")
    hp = {
        "N_LAYER": int(field(r, "llama.block_count")),
        "DIM": int(field(r, "llama.embedding_length")),
        "FF": int(field(r, "llama.feed_forward_length")),
        "N_HEAD": int(field(r, "llama.attention.head_count")),
        "N_KV_HEAD": int(field(r, "llama.attention.head_count_kv")),
        "HEAD_DIM": int(field(r, "llama.attention.key_length")),
        "ROPE_DIM": int(field(r, "llama.rope.dimension_count")),
        "VOCAB": int(field(r, "llama.vocab_size")),
        "TRAIN_CTX": int(field(r, "llama.context_length")),
    }
    rope_base = float(field(r, "llama.rope.freq_base"))
    eps = float(field(r, "llama.attention.layer_norm_rms_epsilon"))
    if int(field(r, "llama.attention.value_length")) != hp["HEAD_DIM"]:
        fail("value_length != key_length is not supported")
    if hp["ROPE_DIM"] != hp["HEAD_DIM"]:
        fail("partial rotary embedding is not supported")
    if a.ctx > hp["TRAIN_CTX"]:
        fail(f"--ctx {a.ctx} exceeds the training context {hp['TRAIN_CTX']}")

    tensors = {t.name: t for t in r.tensors}
    expected = ["token_embd.weight", "output_norm.weight"]
    expected += [f"blk.{l}.{n}.weight" for l in range(hp["N_LAYER"]) for n in PER_LAYER]
    tied = "output.weight" not in tensors
    if not tied:
        expected.append("output.weight")
    missing = [n for n in expected if n not in tensors]
    extra = [n for n in tensors if n not in expected]
    if missing or extra:
        fail(f"tensor set mismatch, missing={missing[:5]} extra={extra[:5]}")

    total = sum(int(t.n_bytes) for t in r.tensors)
    print(f"{'name':28s} {'type':6s} {'shape (ne0, ne1)':18s} {'bytes':>11s} {'share':>6s}")
    for name in expected:
        t = tensors[name]
        shape = "x".join(str(int(s)) for s in t.shape)
        print(f"{name:28s} {t.tensor_type.name:6s} {shape:18s} {int(t.n_bytes):11d} {100*int(t.n_bytes)/total:5.2f}%")
    print(f"total {total} bytes, tied output head: {tied}")

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    offsets = {}  # key -> byte offset
    wtype = None

    def put(key: str, arr: np.ndarray) -> None:
        pad = (-len(buf)) % a.align
        buf.extend(b"\0" * pad)
        offsets[key] = len(buf)
        buf.extend(np.ascontiguousarray(arr).tobytes())

    def emit(name: str, key: str, is_vec: bool) -> None:
        nonlocal wtype
        t = tensors[name]
        ne = [int(s) for s in t.shape]
        if is_vec:
            if t.tensor_type != GGMLQuantizationType.F32 or len(ne) != 1:
                fail(f"{name}: expected a F32 vector, got {t.tensor_type.name} {ne}")
            put(key, np.asarray(t.data, dtype="<f4").reshape(-1))
            return
        if len(ne) != 2:
            fail(f"{name}: expected 2D, got {ne}")
        cols, rows = ne
        if t.tensor_type == GGMLQuantizationType.F32:
            this = "F32"
            put(key, np.asarray(t.data, dtype="<f4").reshape(rows, cols))
        elif t.tensor_type == GGMLQuantizationType.Q8_0:
            this = "Q8_0"
            if cols % QK8_0:
                fail(f"{name}: cols {cols} not a multiple of {QK8_0}")
            raw = np.asarray(t.data, dtype=np.uint8).reshape(rows, cols // QK8_0, 2 + QK8_0)
            d = raw[:, :, :2].copy().view("<u2").reshape(rows, cols // QK8_0)
            q = raw[:, :, 2:].copy().view(np.int8).reshape(rows, cols)
            base, _, layer = key.partition("@")
            put(f"{base}_Q" + (f"@{layer}" if layer else ""), q)
            put(f"{base}_D" + (f"@{layer}" if layer else ""), d)
        else:
            fail(f"{name}: unsupported tensor type {t.tensor_type.name}")
        if wtype is None:
            wtype = this
        elif wtype != this:
            fail(f"{name}: mixed matrix types {wtype} and {this} are not supported by the spike")

    emit("token_embd.weight", "TOKEN_EMBD", False)
    for l in range(hp["N_LAYER"]):
        for n in PER_LAYER:
            emit(f"blk.{l}.{n}.weight", f"{n.upper()}@{l}", n.endswith("norm"))
    emit("output_norm.weight", "OUTPUT_NORM", True)
    if not tied:
        emit("output.weight", "OUTPUT", False)
    buf.extend(b"\0" * ((-len(buf)) % a.align))
    (out / "weights.bin").write_bytes(bytes(buf))

    L = hp["N_LAYER"]
    h = ["/* generated by spike/dump.py, do not edit */",
         "#ifndef WEIGHTS_LAYOUT_H", "#define WEIGHTS_LAYOUT_H", "",
         f"/* source: {pathlib.Path(a.gguf).name} */",
         f"#define M_WTYPE_{wtype} 1"]
    for k, v in hp.items():
        h.append(f"#define M_{k} {v}")
    h += [f"#define M_CTX {a.ctx}",
          f"#define M_ROPE_BASE {rope_base!r}f",
          f"#define M_NORM_EPS {float(np.float32(eps)):.9g}f",
          f"#define M_TIED_OUTPUT {1 if tied else 0}",
          f"#define M_WEIGHTS_ALIGN {a.align}",
          f"#define M_WEIGHTS_BYTES {len(buf)}UL", ""]
    globals_ = sorted(k for k in offsets if "@" not in k)
    for k in globals_:
        h.append(f"#define W_{k} {offsets[k]}UL")
    h.append("")
    layer_keys = sorted({k.split("@")[0] for k in offsets if "@" in k})
    for k in layer_keys:
        vals = ", ".join(f"{offsets[f'{k}@{l}']}UL" for l in range(L))
        h.append(f"static const unsigned long W_{k}[M_N_LAYER] = {{ {vals} }};")
    h += ["", "#endif", ""]
    (out / "weights_layout.h").write_text("\n".join(h))
    print(f"wrote {out/'weights.bin'} ({len(buf)} bytes) and {out/'weights_layout.h'}, type {wtype}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
