#!/usr/bin/env python3
"""Frame size decision: noul answers at a smaller frame (default 256x256, 64 image
tokens; --small 384 for 144) against 512x512 (256 tokens) on the scenes of vjev_scenes.py, under a rule fixed before the measurement.

usage: vjev_size_compare.py SCENES_DIR DIR512 DIR256 [--json out.json]
  DIRxxx holds either vjev_ref.py outputs (<scene>__<key>.npz) or vjev_decide outputs
  (<scene>.p: one line "<index> <p>" per question in vjev_scenes.QUESTIONS order).

64 tokens pass only if all of:
  (a) same yes/no (p >= 0.5) as at 512 on >= 95% of the questions;
  (b) no missed hazard: no car, person or red light question with yes at 512, no at 256;
  (c) every confident 512 answer (|p - 0.5| >= 0.2) keeps its decision.
Accuracy against the scene ground truth is reported for both sizes (not gated).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vjev_scenes import QUESTIONS  # noqa: E402

KEYS = [k for k, _ in QUESTIONS]
HAZARDS = {"car", "person", "red"}


def load(d: Path, scene: str) -> list[float]:
    if (d / f"{scene}.p").exists():
        rows = [line.split() for line in (d / f"{scene}.p").read_text().splitlines() if line.strip()]
        return [float(p) for _, p in sorted(rows, key=lambda r: int(r[0]))]
    return [float(np.load(d / f"{scene}__{k}.npz")["probs"][0]) for k in KEYS]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes")
    ap.add_argument("d512")
    ap.add_argument("d256")
    ap.add_argument("--json")
    ap.add_argument("--small", type=int, default=256, help="frame size of D256, for the labels")
    a = ap.parse_args()
    truth = [json.loads(line) for line in (Path(a.scenes) / "truth.jsonl").read_text().splitlines() if line.strip()]
    rows = []
    for t in truth:
        p5, p2 = load(Path(a.d512), t["scene"]), load(Path(a.d256), t["scene"])
        for k, x5, x2 in zip(KEYS, p5, p2):
            rows.append({"scene": t["scene"], "key": k, "p512": x5, "p256": x2, "truth": bool(t[k]), "depth": t.get("depth")})
    n = len(rows)
    agree = sum((r["p512"] >= 0.5) == (r["p256"] >= 0.5) for r in rows)
    missed = [r for r in rows if r["key"] in HAZARDS and r["p512"] >= 0.5 and r["p256"] < 0.5]
    conf_lost = [r for r in rows if abs(r["p512"] - 0.5) >= 0.2 and (r["p512"] >= 0.5) != (r["p256"] >= 0.5)]
    ok = agree >= 0.95 * n and not missed and not conf_lost
    print(f"agreement {agree}/{n} = {agree / n:.1%} (rule >= 95%)")
    print(f"missed hazards (yes at 512, no at {a.small}): {len(missed)}" + "".join(f"\n  {r['scene']} {r['key']} {r['p512']:.3f} -> {r['p256']:.3f} depth {r['depth']}" for r in missed))
    print(f"confident 512 answers lost: {len(conf_lost)}" + "".join(f"\n  {r['scene']} {r['key']} {r['p512']:.3f} -> {r['p256']:.3f}" for r in conf_lost))
    print("accuracy vs ground truth (not gated):")
    for k in KEYS + ["all"]:
        sel = [r for r in rows if k == "all" or r["key"] == k]
        acc5 = sum((r["p512"] >= 0.5) == r["truth"] for r in sel) / len(sel)
        acc2 = sum((r["p256"] >= 0.5) == r["truth"] for r in sel) / len(sel)
        pos = sum(r["truth"] for r in sel)
        print(f"  {k:7s} 512 {acc5:6.1%}  {a.small} {acc2:6.1%}  ({len(sel)} questions, {pos} true)")
    print(f"{'PASS' if ok else 'FAIL'}: {a.small}x{a.small} frames ({(a.small // 32) ** 2} image tokens) {'accepted' if ok else 'rejected'} (frame size rule)")
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rows, "agree": agree, "n": n, "missed": len(missed), "conf_lost": len(conf_lost), "pass": ok}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
