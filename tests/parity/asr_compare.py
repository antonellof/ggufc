"""Speech to text gate: the generated audio encoder and llama.cpp's against a float64
truth, and the transcripts.

    python asr_compare.py <generated dir> <mmproj.gguf> [--ref out/asr/ref32]
                          [--audio out/asr/audio32] [--json out.json] [--bin build/fs/model]

<audio> holds float32 16 kHz recordings (NAME.f32, made by asr_audio.sh); <ref> holds
llama.cpp's output for each (llama_asr: NAME.embd, NAME.ids) and gets asr_ref.py's
float64 embeddings (NAME.f64.npy) when they are missing. Each recording is encoded by the
generated encoder (model -A) and compared with the truth as an SNR; llama.cpp's
embeddings likewise. Pass:
  1. every recording gives llama.cpp's number of embedding rows,
  2. over all recordings the generated encoder's SNR is not significantly below
     llama.cpp's: one sided exact Wilcoxon signed rank test, p >= 0.05 (as the voice
     decoder's gate; 32 recordings, since one draw of float rounding moves a
     recording's SNR by up to about 2.5 dB in every engine),
  3. the greedy transcript (model -ai: encoder, prompt and text decoder end to end) has
     llama.cpp's token ids.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from voc_compare import snr, wilcoxon_greater  # noqa: E402


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{cmd[0]} failed: {r.stderr[-2000:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("mmproj")
    ap.add_argument("--ref", default=str(HERE / "out" / "asr" / "ref32"))
    ap.add_argument("--audio", default=str(HERE / "out" / "asr" / "audio32"))
    ap.add_argument("--json")
    ap.add_argument("--bin", default="build/model", help="the demo binary in <generated dir> (build/fs/model: freestanding)")
    a = ap.parse_args()
    model = pathlib.Path(a.gen) / a.bin
    ref, audio = pathlib.Path(a.ref), pathlib.Path(a.audio)
    rows, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        for wav in sorted(audio.glob("*.f32")):
            name = wav.stem
            truth_path = ref / f"{name}.f64.npy"
            if not truth_path.exists():
                run([sys.executable, HERE / "asr_ref.py", a.mmproj, wav, truth_path])
            truth = np.load(truth_path)
            ll = np.fromfile(ref / f"{name}.embd", dtype=np.float32).reshape(-1, truth.shape[1])
            out = pathlib.Path(tmp) / f"{name}.embd"
            run([model, "-A", wav, out])
            ours = np.fromfile(out, dtype=np.float32)
            same_rows = ours.size == truth.size and ll.shape == truth.shape
            r = {"name": name, "rows": int(truth.shape[0]), "rows_ggufc": int(ours.size // truth.shape[1]), "rows_llama": int(ll.shape[0])}
            if same_rows:
                ours = ours.reshape(truth.shape)
                r["snr_ggufc"], r["snr_llama"] = snr(truth, ours), snr(truth, ll)
            ids = [int(x) for x in (ref / f"{name}.ids").read_text().split()]
            n_prompt = max(i for i, v in enumerate(ids) if v < 0) + 7  # audio_end, im_end, \n, im_start, assistant, \n
            want = ids[n_prompt:]
            got = [int(x) for x in run([model, "-ai", wav]).splitlines()[0].split()]
            r["ids_equal"] = got == want
            r["n_gen"] = len(want)
            ok = ok and same_rows and r["ids_equal"]
            rows.append(r)
            print(
                f"{name}: rows {r['rows_ggufc']}/{r['rows']}  SNR ggufc {r.get('snr_ggufc', float('nan')):6.2f} dB  "
                f"llama.cpp {r.get('snr_llama', float('nan')):6.2f} dB  transcript {'equal' if r['ids_equal'] else 'DIFFERS'} ({len(want)} ids)"
            )
    p = wilcoxon_greater([r["snr_llama"] - r["snr_ggufc"] for r in rows]) if ok else 0.0
    ok = ok and bool(rows) and p >= 0.05
    print(f"{'PASS' if ok else 'FAIL'} speech to text gate: {len(rows)} recordings, Wilcoxon p {p:.3f} (>= 0.05), rows and transcripts equal")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"recordings": rows, "wilcoxon_p": p, "pass": ok}, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
