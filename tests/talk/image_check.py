"""R7 gate: the kernel image's talk=1 run against the hosted model -R on the same
microphone file. Per turn: segment, heard ids, answer ids, logits CRC-32 and clauses
equal (segment lengths: the hosted times include the answers); the answers' audio
(QEMU wav, s16) bit identical to the hosted speaker stream rounded to s16; latency p50 / p99 / max.

    python image_check.py <console.jsonl|console.txt> <spk.wav> <host.err> <host_spk.f32>
"""
import json
import sys

import numpy as np

con, wav, herr, hspk = sys.argv[1:5]
lines = []
for l in open(con):
    try:
        lines.append(json.loads(l)["line"])
    except (ValueError, KeyError, TypeError):
        lines.append(l)
img = [json.loads(s.strip()) for s in lines if s.strip().startswith('{"turn"')]
host = [json.loads(l) for l in open(herr) if l.startswith('{"turn"')]
ok = len(img) == len(host) and len(img) > 0
print(f"turns: image {len(img)}, hosted {len(host)}")

# QEMU's wav audiodev (stereo s16, 44 byte header, sizes not always written)
raw = np.fromfile(wav, np.int16, offset=44)
a = raw[: len(raw) // 2 * 2].reshape(-1, 2)[:, 0].astype(np.int32)
h = np.fromfile(hspk, np.float32) * 32767.0
h = np.clip(h, -32768, 32767)
h = np.where(h < 0, h - 0.5, h + 0.5).astype(np.int32)


def bursts(x, gap):
    """runs of non-silence separated by at least gap zero samples"""
    nz = np.nonzero(x)[0]
    if len(nz) == 0:
        return []
    cuts = np.nonzero(np.diff(nz) > gap)[0]
    starts = np.r_[nz[0], nz[cuts + 1]]
    ends = np.r_[nz[cuts], nz[-1]] + 1
    return [x[s:e] for s, e in zip(starts, ends)]


# QEMU records only what the guest plays: the answers back to back, each turn's
# "samples" long; the hosted stream has the answers between silences
hb = bursts(h, 32000 * 0.25)
ab, k = [], 0
for t in img:
    ab.append(a[k : k + t["samples"]])
    k += t["samples"]


def trim(x):
    nz = np.nonzero(x)[0]
    return x[nz[0] : nz[-1] + 1] if len(nz) else x


audio_ok = k == len(a) and len(ab) == len(hb) and all(np.array_equal(trim(x), y) for x, y in zip(ab, hb))
print(f"answers' audio: image {len(ab)} answers ({k} of {len(a)} samples), hosted {len(hb)}, {'bit identical' if audio_ok else 'DIFFER'}")
if not audio_ok:
    for i, (x, y) in enumerate(zip(ab, hb)):
        x = trim(x)
        m = min(len(x), len(y))
        print(f"  answer {i + 1}: {len(x)} vs {len(y)} samples, max diff {np.max(np.abs(x[:m] - y[:m])) if m else 0}")
ok &= audio_ok
lat = []
for i, (x, y) in enumerate(zip(img, host)):
    # the hosted times run on the speaker clock (answers included): compare lengths
    seg = int(round(y["end_s"] * 16000)) - int(round(y["start_s"] * 16000))
    same = {
        "seg": x["seg"][1] - x["seg"][0] == seg,
        "heard_ids": x["heard_ids"] == y["heard_ids"],
        "ids": x["ids"] == y["ids"],
        "crc": x["logits_crc32"].lower() == y["logits_crc32"].lower(),
        "clauses": x["clauses"] == y["clauses"],
    }
    bad = [k for k, v in same.items() if not v]
    ok &= not bad
    lat.append(x["latency_ms"])
    print(f"turn {x['turn']}: {'equal' if not bad else 'DIFFER ' + ' '.join(bad)}; latency {x['latency_ms']} ms, gaps {x['starved']}, dropped {x['dropped']}  {x['heard'][:50]!r}")
    if not same["seg"]:
        print(f"  segment image {x['seg'][1] - x['seg'][0]} samples, hosted {seg}")
    ok &= x["starved"] == 0
lat = np.array(lat)
print(f"latency p50 {np.percentile(lat, 50):.0f} p99 {np.percentile(lat, 99):.0f} max {lat.max()} ms")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
