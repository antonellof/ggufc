#!/bin/sh
# Multicore builds are bit identical to the single core build: the same GGUF converted
# for 1..4 cores (generic and NEON targets) must generate the same tokens with the
# same CRC-32 over every step's logits (model -H).
#   ./check.sh <model.gguf> [question]
set -eu
cd "$(dirname "$0")/../.."
GGUF=$1
Q=${2:-"What is the capital of France? Answer in one sentence."}
G=target/release/ggufc
cargo build --release -q
fail=0
for t in generic neon; do
    ref=""
    for n in 1 2 3 4; do
        d=out/multicore-$t-$n
        $G convert "$GGUF" --target targets/host-$t.toml --ctx 512 --cores $n -o "$d" >/dev/null
        make -s -C "$d" >/dev/null
        h=$("$d/build/model" -H "$Q" 32 2>/dev/null | tail -2 | tr '\n' ' ')
        if [ -z "$ref" ]; then ref=$h; fi
        if [ "$h" = "$ref" ]; then echo "PASS $t cores=$n $(echo "$h" | grep -o 'logits_crc32: [0-9a-f]*')"
        else echo "FAIL $t cores=$n: $h vs $ref"; fail=1; fi
    done
done
exit $fail
