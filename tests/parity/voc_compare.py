"""Voice decoder gate: generated decoder and llama.cpp against a float64 truth.

    python voc_compare.py <generated dir> <model.gguf> <mmproj.gguf> <ref dir> [--json out.json]

<ref dir> holds ref_logits.py --hidden output (pNN.hidden.npy, pNN.tokens.npy,
pNN.meta.json). Each prompt's feature frames are the hidden states that predicted its
generated tokens up to [STOP] (the prompt's last state first), as llama.cpp's speech
pipeline collects them. Each utterance is decoded three ways: the generated decoder
(model -V, streamed), llama.cpp's libmtmd (llama_vocos) and vocos_ref.py (float64).
Pass: every utterance has llama.cpp's sample count, and over all utterances the
generated decoder's SNR against the float64 truth is not significantly below
llama.cpp's: one sided exact Wilcoxon signed rank test on the paired SNRs, p >= 0.05.
(Per utterance, which of the two is closer is decided by float32 rounding noise.)
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
STOP = 3  # Soprano's [STOP]


def snr(truth, x):
    err = ((truth - x) ** 2).sum()
    return float("inf") if err == 0 else 10 * np.log10((truth ** 2).sum() / err)


def wilcoxon_greater(d):
    """Exact one sided p of the Wilcoxon signed rank test, H1: d tends to be > 0.
    Zero differences are dropped, ties get average ranks."""
    d = [x for x in d if x != 0]
    if not d:
        return 1.0
    a = sorted(abs(x) for x in d)
    rank = {v: (2 * a.index(v) + a.count(v) + 1) / 2 for v in a}
    r2 = [int(round(2 * rank[abs(x)])) for x in d]  # doubled ranks: integers with ties
    w2 = sum(ri for ri, x in zip(r2, d) if x > 0)
    # count[s]: sign patterns whose positive doubled ranks sum to s (exact, O(n * sum))
    count = [1] + [0] * sum(r2)
    for ri in r2:
        for t in range(len(count) - 1, ri - 1, -1):
            count[t] += count[t - ri]
    return sum(count[w2:]) / 2 ** len(r2)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{cmd[0]} failed: {r.stderr[-2000:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("model")
    ap.add_argument("mmproj")
    ap.add_argument("ref")
    ap.add_argument("--json")
    a = ap.parse_args()
    work = pathlib.Path(a.gen) / "voccheck"
    work.mkdir(exist_ok=True)
    rows, ok = [], True
    for mp in sorted(pathlib.Path(a.ref).glob("p*.meta.json")):
        stem = mp.name[: -len(".meta.json")]
        n_prompt = json.load(open(mp))["n_prompt"]
        hidden = np.load(pathlib.Path(a.ref) / f"{stem}.hidden.npy")
        gen = np.load(pathlib.Path(a.ref) / f"{stem}.tokens.npy")[n_prompt:]
        stops = np.where(gen == STOP)[0]
        end = n_prompt - 1 + (stops[0] if len(stops) else len(gen))
        feats = work / f"{stem}.feats"
        hidden[n_prompt - 1:end].astype("<f4").tofile(feats)
        paths = {k: work / f"{stem}.{k}.pcm" for k in ("ggufc", "llama", "f64")}
        run([str(pathlib.Path(a.gen) / "build" / "model"), "-V", str(feats), str(paths["ggufc"])])
        run([str(HERE / "llama_vocos"), a.model, a.mmproj, str(feats), str(paths["llama"])])
        run([sys.executable, str(HERE / "vocos_ref.py"), a.mmproj, str(feats), str(paths["f64"])])
        pcm = {k: np.fromfile(p, dtype="<f4").astype(np.float64) for k, p in paths.items()}
        same_len = len(pcm["ggufc"]) == len(pcm["llama"]) == len(pcm["f64"])
        row = {"prompt": stem, "frames": int(end - n_prompt + 1), "samples": len(pcm["llama"]), "same_length": same_len}
        if same_len:
            row.update(snr_ggufc=snr(pcm["f64"], pcm["ggufc"]), snr_llama=snr(pcm["f64"], pcm["llama"]),
                       max_abs_ggufc=float(np.abs(pcm["f64"] - pcm["ggufc"]).max()), max_abs_llama=float(np.abs(pcm["f64"] - pcm["llama"]).max()),
                       max_abs_ggufc_vs_llama=float(np.abs(pcm["ggufc"] - pcm["llama"]).max()))
        ok &= same_len
        rows.append(row)
        print(f"{stem}: {row['frames']} frames, {row['samples']} samples, SNR vs float64: ggufc {row.get('snr_ggufc', 0):.1f} dB, "
              f"llama.cpp {row.get('snr_llama', 0):.1f} dB; max abs error ggufc {row.get('max_abs_ggufc', 0):.2e}, llama.cpp {row.get('max_abs_llama', 0):.2e}"
              f"{'' if same_len else '  FAIL: sample count differs'}")
    p = wilcoxon_greater([r["snr_llama"] - r["snr_ggufc"] for r in rows]) if ok else 0.0
    ok &= bool(rows) and p >= 0.05
    print(("PASS" if ok else "FAIL") + f" voice gate: {len(rows)} utterances, same length as llama.cpp; SNR vs float64 not below llama.cpp's, one sided Wilcoxon p {p:.3f} >= 0.05")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"utterances": rows, "wilcoxon_p": p, "pass": ok}, indent=1) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
