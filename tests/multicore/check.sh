#!/bin/sh
# Multicore builds are bit identical to the single core build: the same GGUF converted
# for 1..4 cores (generic and NEON targets) must generate the same tokens with the
# same CRC-32 over every step's logits (model -H). With RUNS=n (default 1) every build
# runs n times, 12 at a time, so the cores are preempted at random points: a missing
# barrier shows up as a different CRC in some runs (an idle machine can hide it).
#   [RUNS=n] ./check.sh <model.gguf> [question]
set -eu
cd "$(dirname "$0")/../.."
GGUF=$1
Q=${2:-"What is the capital of France? Answer in one sentence."}
G=target/release/ggufc
RUNS=${RUNS:-1}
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
        odd=0
        if [ "$RUNS" -gt 1 ]; then
            i=0
            while [ $i -lt "$RUNS" ]; do
                j=0
                while [ $j -lt 12 ] && [ $i -lt "$RUNS" ]; do
                    "$d/build/model" -H "$Q" 32 2>/dev/null | tail -2 | tr '\n' ' ' > "$d/run$i.txt" &
                    i=$((i + 1)); j=$((j + 1))
                done
                wait
            done
            for f in "$d"/run*.txt; do [ "$(cat "$f")" = "$ref" ] || odd=$((odd + 1)); done
            rm -f "$d"/run*.txt
        fi
        if [ "$h" = "$ref" ] && [ $odd -eq 0 ]; then echo "PASS $t cores=$n runs=$((RUNS)) $(echo "$h" | grep -o 'logits_crc32: [0-9a-f]*')"
        else echo "FAIL $t cores=$n: $odd of $RUNS repeated runs differ; $h vs $ref"; fail=1; fi
    done
done
exit $fail
