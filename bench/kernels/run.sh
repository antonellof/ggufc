#!/bin/sh
# Decode matmul kernels, one thread: GGUFC's NEON kernels against ggml's vec_dot kernels of
# the pinned llama.cpp (no repacking), same random weights, Llama-3.2-1B shapes.
# Writes bench/results/<stamp>-kernels.json.
#   LLAMA_DIR=<llama.cpp checkout with build-cpu/> bench/kernels/run.sh
set -eu
cd "$(dirname "$0")/../.."
L=${LLAMA_DIR:-$HOME/Dev/ggufc-ref/llama.cpp}
B=$L/build-cpu/ggml/src
mkdir -p bench/kernels/build
cc -std=c99 -O3 -mcpu=native -I "$L/ggml/include" bench/kernels/kbench.c "$B/libggml.a" "$B/libggml-cpu.a" "$B/libggml-base.a" \
    -framework Accelerate -framework Foundation -lc++ -o bench/kernels/build/kbench
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=bench/results/$STAMP-kernels.json
{
    printf '{"date_utc": "%s", "machine": "%s", "cc": "%s", "llama_cpp_commit": "%s", "ggufc_commit": "%s", "runs": [\n' \
        "$STAMP" "$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)" "$(cc --version | head -1)" \
        "$(git -C "$L" rev-parse --short HEAD)" "$(git rev-parse --short HEAD)"
    sep=""
    for i in 1 2 3; do
        bench/kernels/build/kbench | while read -r ty rows x cols mb _u g gv _u2 f fv _u3 _r ratio; do
            printf '%s{"run": %d, "type": "%s", "rows": %s, "cols": %s, "ggml_gbs": %s, "ggufc_gbs": %s}' "$sep" "$i" "$ty" "$rows" "$cols" "$gv" "$fv"
            sep=",
"
        done
        sep=",
"
    done
    printf '\n]}\n'
} > "$OUT.tmp"
python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
echo "$OUT"
