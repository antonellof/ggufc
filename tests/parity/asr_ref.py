"""Float64 reference of the Qwen3-ASR audio encoder (GGUF projector type qwen3a).

  asr_ref.py <mmproj.gguf> <audio.f32> <out.npy> [--mel out-mel.npy]

audio.f32: float32 mono samples at 16 kHz. Writes the audio embeddings [n][proj_dim]
of every 800-frame window, in order, as llama.cpp's libmtmd feeds them to the text
decoder. Every step is computed in float64 from the dequantized weights; this is the
ground truth both GGUFC and llama.cpp are measured against.

Front end (WhisperFeatureExtractor as llama.cpp's mtmd_audio_preprocessor_qwen3a):
reflect padding of n_fft/2, periodic Hann window, |FFT|^2 of 400 samples every 160,
Slaney mel filterbank (128 bins, area normalized), log10(max(x, 1e-10)), the last frame
dropped, clamp to max - 8, (x + 4) / 4, windows of 800 frames.
Encoder per window: 100-frame chunks (the last zero padded), 3 x (conv2d 3x3 stride 2
pad 1 + bias + GELU-erf), features c * 16 + f, linear 7680 -> d, position embeddings
0..12 per chunk, padded outputs dropped, transformer (LayerNorm, attention with biases
over the whole window, GELU-erf FFN), post LayerNorm, MLP projector (GELU-erf).
"""
import argparse
import math
import os
import sys

import numpy as np
from scipy.special import erf

sys.path.insert(0, os.path.join(os.environ.get("LLAMA_DIR", os.path.expanduser("~/Dev/ggufc-ref/llama.cpp")), "gguf-py"))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

N_FFT, HOP, SR, N_MEL, WINDOW, CHUNK = 400, 160, 16000, 128, 800, 100


def tensors(path):
    r = gguf.GGUFReader(path)
    out = {}
    for t in r.tensors:
        a = dequantize(t.data, t.tensor_type).astype(np.float64)
        out[t.name] = a.reshape([int(d) for d in reversed(t.shape)])
    kv = {}
    for k, f in r.fields.items():
        if k.startswith("clip.audio."):
            v = f.parts[f.data[0]]
            kv[k[len("clip.audio."):]] = v.tobytes().decode() if v.dtype == np.uint8 else v[0].item()
    return out, kv


def mel_filters():
    def hz_to_mel(f):
        return f * 3 / 200.0 if f < 1000.0 else 15.0 + math.log(f / 1000.0) / (math.log(6.4) / 27.0)

    def mel_to_hz(m):
        return m * 200.0 / 3 if m < 15.0 else 1000.0 * math.exp((m - 15.0) * (math.log(6.4) / 27.0))

    lo, hi = hz_to_mel(0.0), hz_to_mel(SR / 2)
    hz = [mel_to_hz(lo + (hi - lo) * i / (N_MEL + 1)) for i in range(N_MEL + 2)]
    nb = N_FFT // 2 + 1
    fb = np.zeros((N_MEL, nb))
    for m in range(N_MEL):
        l, c, r = hz[m], hz[m + 1], hz[m + 2]
        for k in range(nb):
            f = k * SR / N_FFT
            if l <= f <= c:
                w = (f - l) / max(1e-30, c - l)
            elif c < f <= r:
                w = (r - f) / max(1e-30, r - c)
            else:
                w = 0.0
            fb[m, k] = w * 2.0 / max(1e-30, r - l)
    return fb


def log_mel(x):
    n = len(x)
    pad = N_FFT // 2
    p = np.zeros(n + 2 * pad)
    p[pad:pad + n] = x
    for i in range(pad):
        p[i] = x[pad - i] if pad - i < n else 0.0
        p[n + pad + i] = x[n - 2 - i] if n - 2 - i >= 0 else 0.0
    hann = 0.5 * (1.0 - np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT))
    n_len = (len(p) - N_FFT) // HOP + 1
    frames = np.stack([p[i * HOP:i * HOP + N_FFT] * hann for i in range(n_len)])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = np.log10(np.maximum(power @ mel_filters().T, 1e-10)).T  # [n_mel][n_len]
    n_eff = max(1, min(n_len - 1, n // HOP))
    mel = mel[:, :n_eff]
    mel = (np.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0
    return mel


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def conv2d(x, w, b):
    """x [C][H][W], w [O][C][3][3], stride 2, padding 1 -> [O][H'][W']"""
    c, h, wd = x.shape
    oh, ow = (h - 1) // 2 + 1, (wd - 1) // 2 + 1
    xp = np.zeros((c, h + 2, wd + 2))
    xp[:, 1:h + 1, 1:wd + 1] = x
    cols = np.empty((c, 3, 3, oh, ow))
    for i in range(3):
        for j in range(3):
            cols[:, i, j] = xp[:, i:i + 2 * oh:2, j:j + 2 * ow:2]
    y = w.reshape(w.shape[0], -1) @ cols.reshape(c * 9, oh * ow)
    return y.reshape(-1, oh, ow) + b.reshape(-1, 1, 1)


def layernorm(x, w, b, eps):
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def tokens_for_frames(n):
    t = n % CHUNK
    return (n // CHUNK) * 13 + ((((t + 1) // 2 + 1) // 2 + 1) // 2 if t else 0)


def encode_window(mel, T, kv):
    n_frames = mel.shape[1]
    n_chunks = (n_frames + CHUNK - 1) // CHUNK
    m = np.zeros((N_MEL, n_chunks * CHUNK))
    m[:, :n_frames] = mel
    rows = []
    for c in range(n_chunks):
        x = m[None, :, c * CHUNK:(c + 1) * CHUNK]  # [1][mel][time]
        for i in (1, 2, 3):
            x = gelu(conv2d(x, T[f"a.conv2d.{i}.weight"], T[f"a.conv2d.{i}.bias"].reshape(-1)))
        # x [480][16][13] -> tokens [13][480 * 16], feature c * 16 + f
        rows.append(x.transpose(2, 0, 1).reshape(x.shape[2], -1))
    feat = np.concatenate(rows)
    h = feat @ T["a.conv_out.weight"].T
    per = h.shape[0] // n_chunks
    h = h + np.tile(T["a.position_embd.weight"][:per], (n_chunks, 1))
    h = h[:tokens_for_frames(n_frames)]
    d, nh = int(kv["embedding_length"]), int(kv["attention.head_count"])
    hd, eps = d // nh, float(kv["attention.layer_norm_epsilon"])
    for l in range(int(kv["block_count"])):
        p = f"a.blk.{l}."
        x = layernorm(h, T[p + "ln1.weight"], T[p + "ln1.bias"], eps)
        q = x @ T[p + "attn_q.weight"].T + T[p + "attn_q.bias"]
        k = x @ T[p + "attn_k.weight"].T + T[p + "attn_k.bias"]
        v = x @ T[p + "attn_v.weight"].T + T[p + "attn_v.bias"]
        n = len(h)
        q, k, v = (a.reshape(n, nh, hd).transpose(1, 0, 2) for a in (q, k, v))
        s = q @ k.transpose(0, 2, 1) / math.sqrt(hd)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        s /= s.sum(axis=-1, keepdims=True)
        a = (s @ v).transpose(1, 0, 2).reshape(n, d)
        h = h + a @ T[p + "attn_out.weight"].T + T[p + "attn_out.bias"]
        x = layernorm(h, T[p + "ln2.weight"], T[p + "ln2.bias"], eps)
        x = gelu(x @ T[p + "ffn_up.weight"].T + T[p + "ffn_up.bias"])
        h = h + x @ T[p + "ffn_down.weight"].T + T[p + "ffn_down.bias"]
    h = layernorm(h, T["a.post_ln.weight"], T["a.post_ln.bias"], eps)
    h = gelu(h @ T["mm.a.mlp.1.weight"].T + T["mm.a.mlp.1.bias"])
    return h @ T["mm.a.mlp.2.weight"].T + T["mm.a.mlp.2.bias"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mmproj")
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--mel")
    a = ap.parse_args()
    T, kv = tensors(a.mmproj)
    if kv.get("projector_type") != "qwen3a":
        sys.exit(f"projector type {kv.get('projector_type')} is not qwen3a")
    x = np.fromfile(a.audio, dtype=np.float32).astype(np.float64)
    mel = log_mel(x)
    if a.mel:
        np.save(a.mel, mel)
    out = [encode_window(mel[:, o:o + WINDOW], T, kv) for o in range(0, mel.shape[1], WINDOW)]
    np.save(a.out, np.concatenate(out))


if __name__ == "__main__":
    main()
