#!/usr/bin/env bash
# A compiled model vs llama.cpp, single thread, same GGUF, same prompt tokens, ctx 2048.
#
# usage: bench/run.sh <model.gguf> <engine binary> <engine weights file> [runs]
#   ggufc bench calls it with out/<model>/build/model and its weights.bin; the Phase 0
#   spike results were made with spike/build/bin/<quant>-neon/spike.
#
# Environment:
#   LLAMA_DIR    llama.cpp checkout with build-cpu/ (default ~/Dev/ggufc-ref/llama.cpp)
#   PY           python 3 (stdlib only), default python3
#   PROMPT       prompt file (default bench/prompt.txt)
#   RESULTS      output folder (default bench/results)
#   ENGINE_NAME  name in the result file (default ggufc)
#   ENGINE_INFO  free text: target, compiler, flags (recorded in the result file)
#   ENGINE_LIB   object file whose __text is the model library alone (optional)
#   LLAMA_EXTRA  extra llama-completion options, e.g. --no-repack (recorded in the command
#                and in the result file name)
#
# Per engine and run (runs interleaved, one discarded warm-up run per engine first):
#   full run   prompt + 128 greedy tokens: prefill tok/s, decode tok/s, peak RSS
#   ttft run   prompt + 1 token, wall clock of the whole process measured from outside
# Reports the median of the runs, sizes from the binaries, raw output in the JSON.
set -euo pipefail

MODEL=${1:?usage: run.sh <model.gguf> <engine binary> <engine weights file> [runs]}
ENGINE=${2:?engine binary}
EWEIGHTS=${3:?engine weights file}
RUNS=${4:-3}
QUANT=$(basename "$MODEL" .gguf | sed 's/.*-//')
MNAME=$(basename "$MODEL" .gguf | sed "s/-$QUANT\$//")
ENGINE_NAME=${ENGINE_NAME:-ggufc}
ENGINE_INFO=${ENGINE_INFO:-}
ENGINE_LIB=${ENGINE_LIB:-}
N_GEN=128
CTX=2048
THREADS=${THREADS:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
LLAMA_DIR=${LLAMA_DIR:-$HOME/Dev/ggufc-ref/llama.cpp}
PY=${PY:-python3}
LBIN=$LLAMA_DIR/build-cpu/bin
PROMPT=${PROMPT:-$HERE/prompt.txt}
RESULTS=${RESULTS:-$HERE/results}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

[ -f "$MODEL" ] || { echo "missing $MODEL" >&2; exit 1; }
[ -x "$LBIN/llama-completion" ] || { echo "missing $LBIN/llama-completion" >&2; exit 1; }
[ -x "$ENGINE" ] || { echo "missing $ENGINE" >&2; exit 1; }
[ -f "$EWEIGHTS" ] || { echo "missing $EWEIGHTS" >&2; exit 1; }

# Same tokens for both engines: llama-completion drops one trailing newline of a
# prompt file, so tokenize the same stripped text.
printf '%s' "$(cat "$PROMPT")" > "$WORK/prompt.txt"
"$LBIN/llama-tokenize" -m "$MODEL" -f "$WORK/prompt.txt" --ids --log-disable 2>/dev/null | tail -1 \
    | tr -d '[],' | tr ' ' '\n' | grep . > "$WORK/prompt.ids"
N_PROMPT=$(wc -l < "$WORK/prompt.ids" | tr -d ' ')

LLAMA_ARGS=(-m "$MODEL" -f "$WORK/prompt.txt" -c $CTX -t $THREADS -tb $THREADS --temp 0 -no-cnv
            -ctk f32 -ctv f32 -fa off --no-warmup --ignore-eos -ngl 0 --no-display-prompt)
LLAMA_EXTRA=${LLAMA_EXTRA:-}
# shellcheck disable=SC2206
[ -z "$LLAMA_EXTRA" ] || LLAMA_ARGS+=($LLAMA_EXTRA)
LSUFFIX=$(printf '%s' "$LLAMA_EXTRA" | tr -c 'a-z0-9' '-' | sed 's/^-*//;s/-*$//')

# run <name> <outfile> <cmd...>: wall clock of the process measured by one python
# process around fork/exec/wait (spawn overhead ~1 ms, same for both engines);
# /usr/bin/time -l reports peak RSS.
run() {
    local name=$1 out=$2
    shift 2
    $PY -c '
import subprocess, sys, time
out = sys.argv[1]
t0 = time.perf_counter_ns()
with open(out + ".stdout", "w") as so, open(out + ".stderr", "w") as se:
    rc = subprocess.call(["/usr/bin/time", "-l"] + sys.argv[2:], stdout=so, stderr=se)
t1 = time.perf_counter_ns()
open(out + ".wall_ns", "w").write(str(t1 - t0))
sys.exit(rc)' "$out" "$@"
}

# warm-up (discarded): first exec of a new binary pays one time OS checks
run warm "$WORK/warm_llama" "$LBIN/llama-completion" "${LLAMA_ARGS[@]}" -n 1
run warm "$WORK/warm_engine" "$ENGINE" "$WORK/prompt.ids" "$N_PROMPT" 1

for i in $(seq 1 "$RUNS"); do
    run full "$WORK/llama_full_$i" "$LBIN/llama-completion" "${LLAMA_ARGS[@]}" -n $N_GEN
    run full "$WORK/engine_full_$i" "$ENGINE" "$WORK/prompt.ids" "$N_PROMPT" $N_GEN
    run ttft "$WORK/llama_ttft_$i" "$LBIN/llama-completion" "${LLAMA_ARGS[@]}" -n 1
    run ttft "$WORK/engine_ttft_$i" "$ENGINE" "$WORK/prompt.ids" "$N_PROMPT" 1
done

mkdir -p "$RESULTS"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$RESULTS/$STAMP-$ENGINE_NAME-$MNAME-$QUANT-t$THREADS-$(basename "$PROMPT" .txt)${LSUFFIX:+-llama-$LSUFFIX}.json
LLAMA_COMMIT=$(git -C "$LLAMA_DIR" rev-parse HEAD)
LLAMA_TAG=$(git -C "$LLAMA_DIR" describe --tags --exact-match 2>/dev/null || echo unknown)
LLAMA_FLAGS=$(grep -E '^(CMAKE_BUILD_TYPE|CMAKE_C_FLAGS_RELEASE|GGML_METAL|GGML_BLAS|GGML_NATIVE|GGML_LLAMAFILE|GGML_CPU_REPACK|GGML_CPU_KLEIDIAI|GGML_ACCELERATE|BUILD_SHARED_LIBS):' \
    "$LLAMA_DIR/build-cpu/CMakeCache.txt" | tr '\n' ' ')

$PY - "$WORK" "$RUNS" "$OUT" <<EOF
import json, re, statistics, subprocess, sys, os
work, runs, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def rd(p): return open(os.path.join(work, p)).read()
def rss(err): return int(re.search(r"(\d+)\s+maximum resident set size", err).group(1))
def text_bytes(binary):
    s = subprocess.run(["size", "-m", binary], capture_output=True, text=True).stdout
    m = re.search(r"Section (?:__text|\(__TEXT, __text\)): (\d+)", s)  # executable or object file
    return int(m.group(1))
def sh(cmd): return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
E = "$ENGINE_NAME"
rows = {"llama.cpp": [], E: []}
for i in range(1, runs + 1):
    calib = 0
    # llama.cpp: common_perf_print lines
    e = rd(f"llama_full_{i}.stderr")
    pp = float(re.search(r"prompt eval time =\s*[\d.]+ ms /\s*\d+ tokens \(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second", e).group(1))
    tg = float(re.search(r"\n.*?\beval time =\s*[\d.]+ ms /\s*\d+ runs\s*\(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second", e).group(1))
    rows["llama.cpp"].append({"prefill_tok_s": pp, "decode_tok_s": tg, "peak_rss_bytes": rss(e),
        "ttft_ms": (int(rd(f"llama_ttft_{i}.wall_ns")) - calib) / 1e6,
        "raw_full_perf": [l for l in e.splitlines() if "perf_print" in l or "resident" in l],
        "raw_ttft_rss": rss(rd(f"llama_ttft_{i}.stderr"))})
    e = rd(f"engine_full_{i}.stderr")
    j = json.loads(next(l for l in e.splitlines() if l.startswith("{")))
    rows[E].append({"prefill_tok_s": j["prefill_tok_s"], "decode_tok_s": j["decode_tok_s"],
        "peak_rss_bytes": rss(e), "ttft_ms": (int(rd(f"engine_ttft_{i}.wall_ns")) - calib) / 1e6,
        "raw_full": j, "raw_ttft_rss": rss(rd(f"engine_ttft_{i}.stderr"))})
keys = ["decode_tok_s", "prefill_tok_s", "ttft_ms", "peak_rss_bytes"]
med = {k: {m: statistics.median(r[m] for r in v) for m in keys} for k, v in rows.items()}
gguf = "$MODEL"
med["llama.cpp"]["code_text_bytes"] = text_bytes("$LBIN/llama-completion")
med["llama.cpp"]["weights_bytes"] = os.path.getsize(gguf)
med[E]["code_text_bytes"] = text_bytes("$ENGINE")
if "$ENGINE_LIB":
    med[E]["library_text_bytes"] = text_bytes("$ENGINE_LIB")
med[E]["weights_bytes"] = os.path.getsize("$EWEIGHTS")
res = {
  "date_utc": "$STAMP", "model": os.path.basename(gguf), "prompt_file": "$(basename "$PROMPT")", "quant": "$QUANT", "threads": $THREADS, "ctx": $CTX, "n_prompt": $N_PROMPT,
  "n_gen": $N_GEN, "runs": runs, "statistic": "median",
  "machine": {"chip": sh("sysctl -n machdep.cpu.brand_string"), "ncpu": sh("sysctl -n hw.ncpu"),
              "memsize": sh("sysctl -n hw.memsize"), "os": sh("sw_vers -productVersion") + " " + sh("sw_vers -buildVersion")},
  "llama_cpp": {"tag": "$LLAMA_TAG", "commit": "$LLAMA_COMMIT", "cmake": "$LLAMA_FLAGS",
                "command": "llama-completion " + " ".join("""${LLAMA_ARGS[*]}""".split()).replace("$MODEL", os.path.basename(gguf)).replace("$WORK/", "") + " -n {$N_GEN|1}"},
  E: {"binary": os.path.relpath("$ENGINE", "$ROOT"), "git": sh("git -C $ROOT rev-parse HEAD") + ("-dirty" if sh("git -C $ROOT status --porcelain -- crates runtime bench/run.sh") else ""), "cc": sh("cc --version | head -1"),
       "info": "$ENGINE_INFO", "command": os.path.basename("$ENGINE") + " prompt.ids $N_PROMPT {$N_GEN|1}"},
  "method": {
    "prefill_decode": "llama.cpp: common_perf_print 'prompt eval' and 'eval' lines. compiled model: internal CLOCK_MONOTONIC timers in main.c, decode = (n_gen-1)/time after the first token.",
    "ttft": "wall clock of a whole process (fork, exec, load, prompt, 1 sampled token, exit) measured around fork/exec/wait, /usr/bin/time wrapper included for both engines. Page cache warm, process cold. One warm-up run per engine discarded.",
    "peak_rss": "/usr/bin/time -l maximum resident set size of the full run.",
    "code_size": "size -m, Section __text of the executable (llama.cpp static build, so it includes libllama + ggml + common).",
    "library_text": "Section __text of the model library object alone (model, kernels, tokenizer), when given.",
    "weights": "llama.cpp: GGUF file size. compiled model: weights.bin size (weights and tokenizer tables, linked into __TEXT,__const)."},
  "median": med,
  "ratio_engine_over_llama": {m: med[E][m] / med["llama.cpp"][m] for m in med[E] if m in med["llama.cpp"]},
  "runs_raw": rows,
}
json.dump(res, open(out, "w"), indent=2)
print(json.dumps({"file": out, "median": med, "ratio_engine_over_llama": res["ratio_engine_over_llama"]}, indent=2))
EOF
