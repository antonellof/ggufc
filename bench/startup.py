"""Startup cost without prompt compute: whole process wall clock for a 1 token prompt
and 1 sampled token, spike vs llama.cpp, Q8_0, single thread, runs interleaved.

usage: python3 bench/startup.py [runs]   (stdlib only; spike must be built: bench/run.sh does it)
Writes bench/results/<stamp>-q8_0-startup.json.
"""
import json, os, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", Path.home() / "Dev/ggufc-ref/llama.cpp"))
MODEL = Path(os.environ.get("MODEL_DIR", Path.home() / "Dev/ggufc-ref/models")) / "smollm2-135m-instruct-q8_0.gguf"
LBIN = LLAMA_DIR / "build-cpu/bin"
SPIKE = ROOT / "spike/build/bin/q8_0-neon/spike"
TEXT = "Hello"
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10

work = Path(subprocess.run(["mktemp", "-d"], capture_output=True, text=True).stdout.strip())
(work / "p.txt").write_text(TEXT)
ids = subprocess.run([str(LBIN / "llama-tokenize"), "-m", str(MODEL), "-f", str(work / "p.txt"), "--ids", "--log-disable"],
                     capture_output=True, text=True).stdout.strip().splitlines()[-1].strip("[]").replace(",", " ").split()
assert len(ids) == 1, ids
(work / "p.ids").write_text("\n".join(ids) + "\n")
cmds = {
    "llama.cpp": [str(LBIN / "llama-completion"), "-m", str(MODEL), "-f", str(work / "p.txt"), "-c", "2048", "-t", "1", "-tb", "1",
                  "--temp", "0", "-no-cnv", "-ctk", "f32", "-ctv", "f32", "-fa", "off", "--no-warmup", "--ignore-eos", "-ngl", "0",
                  "--no-display-prompt", "-n", "1"],
    "spike": [str(SPIKE), str(work / "p.ids"), "1", "1"],
}


def wall_ms(cmd):
    t0 = time.perf_counter_ns()
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return (time.perf_counter_ns() - t0) / 1e6


for c in cmds.values():  # warm-up, discarded
    wall_ms(c)
raw = {k: [] for k in cmds}
for _ in range(runs):
    for k, c in cmds.items():
        raw[k].append(wall_ms(c))
med = {k: statistics.median(v) for k, v in raw.items()}
stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
res = {"date_utc": stamp, "what": "process wall clock, 1 token prompt + 1 sampled token, ctx 2048, 1 thread, page cache warm",
       "prompt_text": TEXT, "prompt_ids": ids, "runs": runs, "statistic": "median",
       "llama_cpp_commit": subprocess.run(["git", "-C", str(LLAMA_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
       "spike_git": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
       "commands": cmds, "median_ms": med, "llama_over_spike": med["llama.cpp"] / med["spike"], "raw_ms": raw}
out = ROOT / "bench/results" / f"{stamp}-q8_0-startup.json"
out.write_text(json.dumps(res, indent=2))
print(out.name, json.dumps({"median_ms": med, "llama_over_spike": res["llama_over_spike"], "raw_ms": raw}))
