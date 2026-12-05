#!/usr/bin/env python3
"""Gate of the generated vision tower (SNR against float64, as for the speech encoder) on the frames of vjev_vis_ref.py.

usage: vjev_vis_compare.py <vjev_see binary> <truth dir> <llama dir> [--json out.json]

For each frame: the generated encoder (vjev_see) on <name>.rgb; its preprocessed
patches must equal the processor's pixel values bit for bit (the first temporal copy;
the two are identical for a still frame); the SNR of its embeddings against the float64
truth is compared with llama.cpp's (<llama dir>/<name>_act.embd, llama_vjev). Pass:
one sided exact Wilcoxon signed rank p >= 0.05 for H1 "llama.cpp's SNR is higher".
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from voc_compare import snr, wilcoxon_greater  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("see")
    ap.add_argument("truth")
    ap.add_argument("llama")
    ap.add_argument("--json")
    a = ap.parse_args()
    truth, work = pathlib.Path(a.truth), pathlib.Path(a.truth) / "ggufc"
    work.mkdir(exist_ok=True)
    rows, ok = [], True
    for tp in sorted(truth.glob("*.vis.npy")):
        name = tp.name[: -len(".vis.npy")]
        t = np.load(tp)
        r = subprocess.run([a.see, str(truth / f"{name}.rgb"), str(work / f"{name}.embd"), str(work / f"{name}.pix")], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"{name}: vjev_see failed: {r.stderr[-1000:]}")
        ms = float(r.stderr.split(" in ")[-1].split()[0])
        hp = np.load(truth / f"{name}.pix.npy")
        n = hp.shape[0]
        h = hp.reshape(n, 3, 2, -1)
        pix = np.fromfile(work / f"{name}.pix", dtype="<f4").reshape(n, -1)
        pix_ok = bool(np.array_equal(h[:, :, 0], h[:, :, 1]) and np.array_equal(pix, h[:, :, 0].reshape(n, -1)))
        mine = np.fromfile(work / f"{name}.embd", dtype="<f4").reshape(t.shape).astype(np.float64)
        ref = np.fromfile(pathlib.Path(a.llama) / f"{name}_act.embd", dtype="<f4").reshape(t.shape).astype(np.float64)
        row = {"frame": name, "pixels_equal": pix_ok, "snr_ggufc": snr(t, mine), "snr_llama": snr(t, ref),
               "max_abs_ggufc": float(np.abs(mine - t).max()), "max_abs_llama": float(np.abs(ref - t).max()), "ms": ms}
        rows.append(row)
        ok &= pix_ok
        print(f"{name:10s} pixels {'equal' if pix_ok else 'DIFFER'}  SNR vs f64: ggufc {row['snr_ggufc']:.1f} dB, "
              f"llama.cpp {row['snr_llama']:.1f} dB  max_abs {row['max_abs_ggufc']:.2e} / {row['max_abs_llama']:.2e}  {ms:.0f} ms")
    if not rows:
        sys.exit(f"no frames in {truth}")
    p = wilcoxon_greater([r["snr_llama"] - r["snr_ggufc"] for r in rows])
    ok &= p >= 0.05
    print(f"{'PASS' if ok else 'FAIL'} vision gate: {len(rows)} frames, pixels equal {sum(r['pixels_equal'] for r in rows)}/{len(rows)}, "
          f"Wilcoxon p {p:.3g} (H1: llama.cpp closer to f64) >= 0.05")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"frames": rows, "wilcoxon_p": p, "pass": ok}, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
