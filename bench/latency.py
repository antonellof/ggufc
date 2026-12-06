"""Per-token decode latency: a compiled model against llama.cpp, on the same prompt ids.

usage: python3 bench/latency.py <model.gguf> <generated dir> [runs]   (stdlib only)
  The generated dir must be built (make); its core count is the thread count for
  llama.cpp. llama.cpp runs twice per round: weight repacking on (its default) and off.

Each engine runs in its own process per run (runs interleaved, one discarded warm-up
each): the prompt (bench/prompt.txt, tokenized by llama-tokenize) as one call, then 128
greedy tokens one call each, every call timed inside the process. Reports, per engine,
the decode step latency over all runs pooled: p50, p90, p99, max, mean, and the
coefficient of variation; plus prefill time. Raw per-step times are in the JSON.
Writes bench/results/<stamp>-latency-<model>-t<threads>.json.

Environment: LLAMA_DIR (default ~/Dev/ggufc-ref/llama.cpp, static build in build-cpu).
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "bench/latency"
LLAMA = Path(os.environ.get("LLAMA_DIR", Path.home() / "Dev/ggufc-ref/llama.cpp"))
B = LLAMA / "build-cpu"
LIBS = [B / "src/libllama.a", B / "ggml/src/libggml.a", B / "ggml/src/libggml-cpu.a", B / "ggml/src/libggml-base.a"]
N_GEN = 128


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def pct(xs, p):
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summary(runs):
    xs = [x / 1e6 for r in runs for x in r["decode_ns"]]
    mean = statistics.fmean(xs)
    return {
        "n_steps": len(xs),
        "p50_ms": pct(xs, 50), "p90_ms": pct(xs, 90), "p99_ms": pct(xs, 99), "max_ms": max(xs),
        "mean_ms": mean, "cv": statistics.pstdev(xs) / mean,
        "prefill_ms_median": statistics.median(r["prefill_ns"] / 1e6 for r in runs),
    }


def main():
    gguf, gdir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    runs = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    header = (gdir / "model.h").read_text()
    cores = int(next(l.split()[2] for l in header.splitlines() if l.startswith("#define M_CORES ")))
    work = Path(tempfile.mkdtemp())
    gbin, lbin = work / "ggufc_latency", work / "llama_latency"
    sh(["cc", "-O2", "-std=c99", "-I", str(gdir), str(HERE / "ggufc_latency.c"), str(gdir / "build/model.o"),
        str(gdir / "build/weights.o"), "-lm", "-lpthread", "-o", str(gbin)])
    sh(["cc", "-O2", "-Wall", "-I", str(LLAMA / "include"), "-I", str(LLAMA / "ggml/include"), "-c",
        str(HERE / "llama_latency.c"), "-o", str(work / "l.o")])
    fw = ["-framework", "Accelerate", "-framework", "Foundation"] if platform.system() == "Darwin" else []
    sh(["c++", "-o", str(lbin), str(work / "l.o")] + [str(x) for x in LIBS] + fw + ["-lpthread"])
    prompt = work / "prompt.txt"
    prompt.write_text((ROOT / "bench/prompt.txt").read_text().rstrip("\n"))
    out = sh([str(B / "bin/llama-tokenize"), "-m", str(gguf), "-f", str(prompt), "--ids", "--log-disable"])
    ids = [int(x) for x in out.strip().splitlines()[-1].strip("[]").split(",") if x.strip()]
    (work / "ids").write_text("\n".join(map(str, ids)) + "\n")
    n = str(len(ids))
    cmds = {
        "ggufc": [str(gbin), str(work / "ids"), n, str(N_GEN)],
        "llama.cpp": [str(lbin), str(gguf), str(work / "ids"), n, str(N_GEN), str(cores), "1"],
        "llama.cpp-norepack": [str(lbin), str(gguf), str(work / "ids"), n, str(N_GEN), str(cores), "0"],
    }
    raw = {k: [] for k in cmds}
    for k, c in cmds.items():  # warm-up, discarded
        sh(c)
    for _ in range(runs):
        for k, c in cmds.items():
            raw[k].append(json.loads(sh(c)))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    git = sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).strip()
    dirty = bool(sh(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]).strip())
    doc = {
        "date_utc": stamp,
        "model": gguf.name,
        "threads": cores,
        "ctx": 2048,
        "n_prompt": len(ids),
        "n_gen": N_GEN,
        "runs": runs,
        "machine": {"chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]).strip(),
                    "ncpu": sh(["sysctl", "-n", "hw.ncpu"]).strip(), "os": platform.mac_ver()[0]},
        "llama_cpp": {"tag": sh(["git", "-C", str(LLAMA), "describe", "--tags"]).strip(),
                      "commit": sh(["git", "-C", str(LLAMA), "rev-parse", "HEAD"]).strip(),
                      "settings": "C API, n_ctx 2048, n_batch 2048, n_ubatch 512, KV F32, flash attention off; use_extra_bufts = repack"},
        "ggufc": {"git": git + ("-dirty" if dirty else ""), "dir": os.path.relpath(gdir, ROOT),
                  "banner": (gdir / "model.c").read_text().splitlines()[0]},
        "method": "each engine in its own process per run, runs interleaved, one warm-up each discarded; "
                  "decode step = wall time (CLOCK_MONOTONIC) of one single-token evaluation call including the logits; "
                  "statistics over all steps of all runs pooled",
        "same_tokens": all(r["ids"] == raw["ggufc"][0]["ids"] for k in raw for r in raw[k]),
        "summary": {k: summary(v) for k, v in raw.items()},
        "runs_raw": raw,
    }
    mname = gguf.stem
    dst = ROOT / "bench/results" / f"{stamp}-latency-{mname}-t{cores}.json"
    dst.write_text(json.dumps(doc) + "\n")
    for k, s in doc["summary"].items():
        print(f"{k:20s} p50 {s['p50_ms']:.2f}  p99 {s['p99_ms']:.2f}  max {s['max_ms']:.2f} ms  cv {s['cv']:.3f}", file=sys.stderr)
    print(dst)


if __name__ == "__main__":
    main()
