"""Checks of a realtime voice chat test run (model -R in.f32 out.f32 with
GGUFC_TALK_DUMP=<run dir>, stderr in <run dir>/turns.jsonl, speaker in <run dir>/out.f32).

    python check.py <generated dir> <conversation prefix> <run dir> [--json result.json]

  turns       one answered turn per spoken one (the detector gate itself is conv.py vad)
  heard       each turn's transcript ids equal model -L on the same segment (the
              speculative transcription changes nothing)
  answer      the answer ids and logits CRC-32 equal model -I on the same transcripts, as
              one conversation, with the same system turn (GGUFC_SYSTEM)
  voice       the speaker stream holds, from each turn's first sample on, every clause
              spoken alone by model -s, back to back (16-bit as model -s writes it;
              checked only for turns without underruns)
  underruns   10 ms player steps with no samples while an answer was being spoken
Reports the latency from the end of the last voiced frame to the first reply sample:
p50, p99, max, and its parts. Informative: transcripts against the reference ones.
"""
import json
import os
import subprocess
import sys
import tempfile
import wave

import numpy as np

SYSTEM = "You are a helpful voice assistant. Answer in one to three short spoken sentences. No lists, no markdown, no emojis."
SAY_RATE = 32000
MAX_GEN = 200


def pcm16(x):
    """model -s's put_pcm: x * 32767 in float, clamped, rounded half away from zero."""
    y = x.astype(np.float32) * np.float32(32767.0)
    y = np.clip(y, np.float32(-32768.0), np.float32(32767.0))
    y = np.where(y < 0, y - np.float32(0.5), y + np.float32(0.5)).astype(np.float32)
    return np.trunc(y).astype(np.int32).astype(np.int16)


def say(model, text, tmp):
    path = os.path.join(tmp, "say.wav")
    subprocess.run([model, "-s", text, path], check=True, capture_output=True)
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def main():
    gen, prefix, run = sys.argv[1:4]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    model = os.path.join(gen, "build", "model")
    truth = json.load(open(prefix + ".json"))["turns"]
    turns = [json.loads(l) for l in open(os.path.join(run, "turns.jsonl")) if l.startswith("{")]
    spk = np.fromfile(os.path.join(run, "out.f32"), np.float32)
    ok = {}
    ok["turns"] = len(turns) == len(truth)
    print(f"turns: {len(turns)} answered, {len(truth)} spoken")

    # heard
    bad = []
    for t in turns:
        seg = os.path.join(run, f"turn{t['turn']:02d}.f32")
        r = subprocess.run([model, "-L", seg], capture_output=True, text=True, check=True).stdout
        ids = [int(v) for v in r.split("heard_ids:")[1].split("\n")[0].split()]
        if ids != t["heard_ids"]:
            bad.append(t["turn"])
    ok["heard"] = not bad
    print(f"heard: {len(turns) - len(bad)}/{len(turns)} transcripts equal model -L on the segment" + (f" (differ: {bad})" if bad else ""))

    # answer
    env = dict(os.environ, GGUFC_SYSTEM=SYSTEM)
    q = "".join(t["heard"] + "\n" for t in turns)
    r = subprocess.run([model, "-I", str(MAX_GEN)], input=q, capture_output=True, text=True, env=env, check=True).stdout.splitlines()
    ref_ids = [[int(v) for v in l.split()[1:]] for l in r if l.startswith("ids:")]
    ref_crc = [l.split()[1] for l in r if l.startswith("logits_crc32:")]
    bad = [t["turn"] for i, t in enumerate(turns) if i >= len(ref_ids) or t["ids"] != ref_ids[i] or t["logits_crc32"] != ref_crc[i]]
    ok["answer"] = not bad
    print(f"answer: {len(turns) - len(bad)}/{len(turns)} answers equal model -I (ids and logits CRC-32)" + (f" (differ: {bad})" if bad else ""))

    # voice
    bad, checked = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for t in turns:
            if t["underruns"]:
                continue
            checked += 1
            want = np.concatenate([say(model, c, tmp) for c in t["clauses"]]) if t["clauses"] else np.zeros(0, np.int16)
            s = int(round(t["first_audio_s"] * SAY_RATE))
            got = pcm16(spk[s : s + len(want)])
            tail = spk[s + len(want) : s + len(want) + SAY_RATE // 10]
            if len(got) != len(want) or not np.array_equal(got, want) or np.any(tail != 0):
                bad.append(t["turn"])
    ok["voice"] = not bad and checked > 0
    print(f"voice: {checked - len(bad)}/{checked} answers equal their clauses spoken alone, sample for sample" + (f" (differ: {bad})" if bad else ""))

    under = sum(t["underruns"] for t in turns)
    ok["underruns"] = under == 0
    print(f"underruns: {under} player steps without samples during an answer ({sum(1 for t in turns if t['underruns'])} turns)")

    lat = np.array([t["latency_ms"] for t in turns])
    part = {
        "detector_wait_ms": [t["turn_end_ms"] - t["vad_end_s"] * 1e3 for t in turns],
        "transcript_ready_ms": [t["heard_ms"] - t["vad_end_s"] * 1e3 for t in turns],
        "asr_ms": [t["asr_ms"] for t in turns],
        "first_clause_after_transcript_ms": [t["first_clause_ms"] - t["heard_ms"] for t in turns],
        "first_tts_after_clause_ms": [t["first_tts_ms"] - t["first_clause_ms"] for t in turns],
    }
    stats = lambda a: {"p50": float(np.percentile(a, 50)), "p99": float(np.percentile(a, 99)), "max": float(np.max(a))}
    print(f"latency (end of speech -> first reply sample): p50 {np.percentile(lat, 50):.0f} ms, p99 {np.percentile(lat, 99):.0f} ms, max {lat.max():.0f} ms")
    for k, v in part.items():
        s = stats(np.array(v))
        print(f"  {k}: p50 {s['p50']:.0f}, p99 {s['p99']:.0f}, max {s['max']:.0f}")
    dropped = sum(t["dropped"] for t in turns)
    print(f"speculations dropped: {dropped}")

    # informative: transcripts against the reference (llama.cpp's, on the whole file)
    refdir = os.path.join(os.path.dirname(__file__), "..", "parity", "out", "asr", "ref32")
    same = 0
    for t, tr in zip(turns, truth):
        f = os.path.join(refdir, tr["name"] + ".txt")
        if os.path.exists(f):
            ref = open(f).read().strip()
            ref = ref.split("<asr_text>")[-1].strip()
            same += ref == t["heard"].strip()
    print(f"transcripts equal to the reference on the whole recording: {same}/{len(turns)} (informative)")

    allok = all(ok.values())
    print("PASS" if allok else "FAIL", {k: v for k, v in ok.items()})
    if out_json:
        json.dump({"checks": ok, "latency_ms": stats(lat), "parts_ms": {k: stats(np.array(v)) for k, v in part.items()}, "underruns": under,
                   "dropped": dropped, "turns": len(turns), "latency_all_ms": lat.tolist()}, open(out_json, "w"), indent=1)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
