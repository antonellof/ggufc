"""Conversation files for the realtime voice chat (model -R, -T).

    python conv.py make <audio dir> <out prefix> [--noise DBFS]
        Joins s00 .. s30 (16 kHz float32) with 1.5 s of silence, 1 s before the first;
        8 of them get a 250 ms pause inside (at the quietest 20 ms near the middle).
        With --noise, white noise at that RMS level over everything. Writes
        <prefix>.f32 and <prefix>.json (per turn: name, speech start and end in seconds,
        = first and last sample above 1e-3 in the clean signal, pause position).
    python conv.py vad <prefix> <model -T output>
        The detector gate: one detected turn per spoken one (none merged, split or
        missed), first voiced frame and end of the last voiced frame within 100 ms of
        the truth.
"""
import json
import sys

import numpy as np

RATE = 16000
GAP, LEAD, PAUSE = 1.5, 1.0, 0.25
PAUSED = ["s03", "s05", "s07", "s10", "s13", "s20", "s22", "s24"]
TOL = 0.100


def make(audio, prefix, noise):
    parts, turns = [np.zeros(int(LEAD * RATE), np.float32)], []
    t = LEAD
    for i in range(31):
        name = f"s{i:02d}"
        x = np.fromfile(f"{audio}/{name}.f32", np.float32)
        pause = None
        if name in PAUSED:
            w = int(0.02 * RATE)
            lo, hi = int(0.35 * len(x)), int(0.65 * len(x))
            e = [np.mean(x[j : j + w] ** 2) for j in range(lo, hi - w, w // 2)]
            j = lo + int(np.argmin(e)) * (w // 2) + w // 2
            x = np.concatenate([x[:j], np.zeros(int(PAUSE * RATE), np.float32), x[j:]])
            pause = t + j / RATE
        nz = np.nonzero(np.abs(x) > 1e-3)[0]
        turns.append({"name": name, "start": t + nz[0] / RATE, "end": t + (nz[-1] + 1) / RATE, "pause": pause})
        parts += [x, np.zeros(int(GAP * RATE), np.float32)]
        t += (len(x) + int(GAP * RATE)) / RATE
    y = np.concatenate(parts)
    if noise is not None:
        rng = np.random.default_rng(1)
        y = y + rng.standard_normal(len(y)).astype(np.float32) * np.float32(10 ** (noise / 20))
    y.astype(np.float32).tofile(prefix + ".f32")
    json.dump({"noise_dbfs": noise, "turns": turns}, open(prefix + ".json", "w"), indent=1)
    print(f"{prefix}.f32: {len(y) / RATE:.1f} s, {len(turns)} turns")


def vad(prefix, out):
    truth = json.load(open(prefix + ".json"))["turns"]
    got = [list(map(float, l.split())) for l in open(out) if l.strip()]
    ok = len(got) == len(truth)
    worst = 0.0
    for i, t in enumerate(truth):
        # the detected turns that overlap this one
        hits = [g for g in got if g[0] < t["end"] + TOL and g[1] > t["start"] - TOL]
        if len(hits) != 1:
            print(f"{t['name']}: {len(hits)} detected turns ({'split' if hits else 'missed'})")
            ok = False
            continue
        g = hits[0]
        ds, de = g[0] - t["start"], g[1] - t["end"]
        worst = max(worst, abs(ds), abs(de))
        bad = abs(ds) > TOL or abs(de) > TOL
        ok &= not bad
        if bad:
            print(f"{t['name']}: start {ds * 1e3:+.0f} ms, end {de * 1e3:+.0f} ms")
    merged = [g for g in got if sum(g[0] < t["end"] + TOL and g[1] > t["start"] - TOL for t in truth) != 1]
    if merged:
        print(f"{len(merged)} detected turns overlap 0 or 2+ spoken turns")
        ok = False
    print(f"{'PASS' if ok else 'FAIL'}: {len(got)} detected, {len(truth)} spoken, worst boundary error {worst * 1e3:.0f} ms")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "make":
        n = float(sys.argv[sys.argv.index("--noise") + 1]) if "--noise" in sys.argv else None
        make(sys.argv[2], sys.argv[3], n)
    else:
        sys.exit(vad(sys.argv[2], sys.argv[3]))
