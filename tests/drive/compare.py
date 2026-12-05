#!/usr/bin/env python3
"""Recorded drive gate: two lockstep drives (sim.py --lockstep N) of the same build, one
hosted (the freestanding build: same math as the image) and one on the kernel image,
must be bit identical: every reply (verb, steering, frame request), every decision
(answers as float bits, verb, rule) and so every frame and car state. Timing fields
(reflex us, decision us) are reported, not compared.

usage: compare.py RUN_A RUN_B [--json out.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(d):
    recs = [json.loads(line) for line in open(Path(d) / "log.jsonl")]
    out = []
    for r in recs:
        if r["k"] == "line" and r["s"][:2] in ("V ", "D "):
            f = r["s"].split()
            if f[0] == "V":
                out.append(" ".join(f[:5]))  # without the reflex time
            else:
                out.append(" ".join(f[:3] + f[4:]))  # without the decision time
    ticks = [r for r in recs if r["k"] == "tick"]
    summ = next(r for r in recs if r["k"] == "summary")
    meta = next(r for r in recs if r["k"] == "meta")
    return out, ticks, summ, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json")
    a = ap.parse_args()
    la, ta, sa, ma = load(a.a)
    lb, tb, sb, mb = load(a.b)
    ok = True
    if not ma["lockstep"] or ma["lockstep"] != mb["lockstep"]:
        print(f"FAIL: not lockstep drives with the same latency ({ma['lockstep']}, {mb['lockstep']})")
        ok = False
    first = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), None)
    if first is not None or len(la) != len(lb):
        i = first if first is not None else min(len(la), len(lb))
        print(f"FAIL: replies differ at line {i}:\n  {la[i] if i < len(la) else '<end>'}\n  {lb[i] if i < len(lb) else '<end>'}")
        ok = False
    states_equal = len(ta) == len(tb) and all(x["state"] == y["state"] for x, y in zip(ta, tb))
    fa, fb = np.load(Path(a.a) / "frames.npz"), np.load(Path(a.b) / "frames.npz")
    frames_equal = sorted(fa.files) == sorted(fb.files) and all(np.array_equal(fa[k], fb[k]) for k in fa.files)
    ok &= states_equal and frames_equal
    nd = sum(x.startswith("D ") for x in la)
    print(f"{ma['mode']} vs {mb['mode']}: {len(la)} replies and decisions ({nd} decisions, {len(fa.files)} frames, {len(ta)} ticks); "
          f"replies {'equal' if first is None and len(la) == len(lb) else 'DIFFER'}, car states {'equal' if states_equal else 'DIFFER'}, "
          f"frames {'equal' if frames_equal else 'DIFFER'}")
    for s in (sa, sb):
        print(f"  {s['mode']}: end s {s['s']} m, crashed {s['crashed']}, events {[e[1] for e in s['events']]}, "
              f"decision ms p50 {s.get('decision_ms', {}).get('p50', 0):.1f} max {s.get('decision_ms', {}).get('max', 0):.1f}")
    print("PASS recorded drive: bit identical" if ok else "FAIL recorded drive")
    if a.json:
        Path(a.json).write_text(json.dumps({"a": sa, "b": sb, "replies": len(la), "decisions": nd, "frames": len(fa.files),
                                            "replies_equal": first is None and len(la) == len(lb), "states_equal": states_equal,
                                            "frames_equal": frames_equal, "pass": ok}, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
