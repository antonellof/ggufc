"""Float64 reference of the Soprano (Vocos) speech decoder, as llama.cpp's graph
defines it: feature frames -> PCM.

    python vocos_ref.py <mmproj.gguf> <feats.f32> <out.pcm>

Every step is the llama.cpp graph (tools/mtmd/models/soprano.cpp and the shared
streaming ISTFT) in float64, except where the graph itself rounds: the depthwise
convolution sees its input and kernel as fp16 (ggml_conv_1d_dw builds an fp16
im2col). Used as the common ground truth of the voice decoder gate: the generated
decoder and llama.cpp are each measured against it.
"""
import sys

import numpy as np
from gguf import GGUFReader

UPSCALE, N_FFT, HOP = 4, 2048, 512  # SopranoDecoder defaults (not in the GGUF)


def load(path):
    r = GGUFReader(path)
    t = {x.name: np.array(x.data, dtype=np.float64).reshape([int(d) for d in reversed(x.shape)]) for x in r.tensors}
    eps = float(r.fields["clip.gen.audio.attention.layer_norm_epsilon"].parts[-1][0])
    return t, eps


def layer_norm(x, w, b, eps):
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu_erf(x):
    from math import erf
    v = np.vectorize(erf)
    return 0.5 * x * (1.0 + v(x / np.sqrt(2.0)))


def f16(x):
    return x.astype(np.float16).astype(np.float64)


def decode(t, eps, feats):
    n = feats.shape[0]
    n_up = UPSCALE * (n - 1) + 1
    pos = np.arange(n_up) / UPSCALE
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    dx = (pos - i0)[:, None]
    x = feats[i0] * (1 - dx) + feats[i1] * dx
    p = "a.gen.wav."
    x = x @ t[p + "input.weight"].T + t[p + "input.bias"]
    x = layer_norm(x, t[p + "norm.weight"], t[p + "norm.bias"], eps)
    l = 0
    while p + f"up.blk.{l}.gamma" in t:
        q = p + f"up.blk.{l}."
        w = f16(t[q + "dwconv.weight"].reshape(x.shape[1], -1).T)  # GGUF [channels][1][k] -> [k][channels]
        k = w.shape[0]
        h = k // 2
        xp = np.vstack([np.zeros((h, x.shape[1])), f16(x), np.zeros((h, x.shape[1]))])
        y = sum(xp[j:j + n_up] * w[j] for j in range(k)) + t[q + "dwconv.bias"]
        y = layer_norm(y, t[q + "norm.weight"], t[q + "norm.bias"], eps)
        y = gelu_erf(y @ t[q + "pw1.weight"].T + t[q + "pw1.bias"])
        y = y @ t[q + "pw2.weight"].T + t[q + "pw2.bias"]
        x = x + y * t[q + "gamma"]
        l += 1
    x = layer_norm(x, t[p + "output_norm.weight"], t[p + "output_norm.bias"], eps)
    x = x @ t[p + "output.weight"].T + t[p + "output.bias"]
    nb = N_FFT // 2 + 1
    mag = np.clip(np.exp(x[:, :nb]), 0.0, 100.0)
    spec = mag * np.exp(1j * x[:, nb:2 * nb])
    win = 0.5 * (1 - np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT))
    frames = np.fft.irfft(spec, n=N_FFT, axis=1)  # the mirrored inverse FFT, 1/N scaled
    total = (n_up - 1) * HOP + N_FFT
    ov, ws = np.zeros(total), np.zeros(total)
    for i in range(n_up):
        ov[i * HOP:i * HOP + N_FFT] += frames[i] * win
        ws[i * HOP:i * HOP + N_FFT] += win * win
    out = np.where(ws > 1e-8, ov / np.where(ws > 1e-8, ws, 1), ov)
    # llama.cpp drops (n_fft - hop) / 2 + hop / 2 = n_fft / 2 samples and keeps (n_up - 1) * hop
    return out[N_FFT // 2: N_FFT // 2 + (n_up - 1) * HOP]


def main():
    t, eps = load(sys.argv[1])
    d = t["a.gen.wav.input.weight"].shape[1]
    feats = np.fromfile(sys.argv[2], dtype="<f4").astype(np.float64).reshape(-1, d)
    decode(t, eps, feats).astype("<f4").tofile(sys.argv[3])


if __name__ == "__main__":
    main()
