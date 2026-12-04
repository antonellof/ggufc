"""Text to speech end to end against llama.cpp.

    python tts_compare.py <generated dir> <model.gguf> <mmproj.gguf> <ref dir> [--json out.json]

For each parity prompt ([STOP][TEXT]text[START] in <ref dir>/pNN.prompt.txt, with
llama.cpp's greedy ids in pNN.ids and hidden states in pNN.hidden.npy) the generated
program speaks the text (model -S text out.wav). Pass: its generated ids equal
llama.cpp's greedy ids through [STOP], and its WAV has the sample count of llama.cpp's
decoder run on llama.cpp's own frames. The SNR between the two (ours rounded to 16 bit)
is reported.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import wave

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
STOP = 3


def main():
    ap = argparse.ArgumentParser()
    for k in ("gen", "model", "mmproj", "ref"):
        ap.add_argument(k)
    ap.add_argument("--json")
    a = ap.parse_args()
    work = pathlib.Path(a.gen) / "ttscheck"
    work.mkdir(exist_ok=True)
    rows, ok = [], True
    for mp in sorted(pathlib.Path(a.ref).glob("p*.meta.json")):
        stem = mp.name[: -len(".meta.json")]
        ref = pathlib.Path(a.ref)
        n_prompt = json.load(open(mp))["n_prompt"]
        prompt = (ref / f"{stem}.prompt.txt").read_text()
        text = prompt.removeprefix("[STOP][TEXT]").removesuffix("[START]").rstrip("\n")
        if text.endswith("[START]"):
            text = text[: -len("[START]")]
        rids = [int(x) for x in (ref / f"{stem}.ids").read_text().split()]
        gen = rids[n_prompt:]
        want = gen[: gen.index(STOP) + 1] if STOP in gen else None
        wav = work / f"{stem}.wav"
        r = subprocess.run([str(pathlib.Path(a.gen) / "build" / "model"), "-S", text, str(wav)], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"model -S failed: {r.stderr[-1000:]}")
        got = [int(x) for x in r.stdout.split("ids:")[1].split()]
        stats = json.loads(r.stderr.strip().splitlines()[-1])
        # llama.cpp end to end: its hidden states through its decoder
        hidden = np.load(ref / f"{stem}.hidden.npy")
        feats = work / f"{stem}.feats"
        hidden[n_prompt - 1 : n_prompt - 1 + len(want) - 1].astype("<f4").tofile(feats)
        lpcm = work / f"{stem}.llama.pcm"
        subprocess.run([str(HERE / "llama_vocos"), a.model, a.mmproj, str(feats), str(lpcm)], check=True, capture_output=True)
        ll = np.fromfile(lpcm, dtype="<f4").astype(np.float64)
        with wave.open(str(wav)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (32000, 1, 2)
            ours = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32767.0
        same_ids = want is not None and got == want
        same_len = len(ours) == len(ll)
        snr = 10 * np.log10((ll**2).sum() / ((ll - ours) ** 2).sum()) if same_len else float("nan")
        row = {"prompt": stem, "ids_equal": same_ids, "n_gen": len(got), "samples": len(ours), "samples_llama": len(ll),
               "snr_vs_llama_db": float(snr), "first_audio_ms": stats["first_audio_ms"], "realtime_factor": stats["realtime_factor"]}
        row["pass"] = same_ids and same_len
        ok &= row["pass"]
        rows.append(row)
        print(f"{stem}: {len(got)} tokens {'equal' if same_ids else 'DIFFER'}, {len(ours)} samples ({'same' if same_len else 'llama.cpp ' + str(len(ll))}), "
              f"SNR vs llama.cpp {snr:.1f} dB, first audio {stats['first_audio_ms']:.0f} ms, {stats['realtime_factor']:.1f}x real time")
    print(("PASS" if ok else "FAIL") + f" text to speech: {len(rows)} prompts, greedy ids equal to llama.cpp's through [STOP], same sample count")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"prompts": rows, "pass": ok}, indent=1) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
