#!/bin/sh
# Data-race check of multicore builds with ThreadSanitizer, independent of plan_cores' own
# barrier rule: the hosted build (worker threads) is compiled with -fsanitize=thread and
# evaluates prompts long enough that every core gets tokens in prefill, then decodes. Any
# ThreadSanitizer report fails the check. (TSan understands the barrier, which uses the
# compiler's __atomic builtins with acquire / release order; a plan with a missing barrier is reported as a data race in the kernel that
# touches the shared memory.)
#   tests/multicore/tsan.sh <model.gguf> [cores...]      (default cores: 2 3 4)
set -eu
cd "$(dirname "$0")/../.."
GGUF=$1; shift
CORES=${*:-2 3 4}
G=target/release/ggufc
cargo build --release -q
fail=0
for t in generic neon; do
    for n in $CORES; do
        d=out/tsan-$t-$n
        rm -rf "$d"
        $G convert "$GGUF" --target targets/host-$t.toml --ctx 512 --cores "$n" -o "$d" >/dev/null
        make -s -C "$d" CC="cc -fsanitize=thread" CFLAGS="-O1 -g -mcpu=native" >/dev/null 2>&1
        reports=0
        for q in "Hi" "What is the capital of France? Answer in one sentence." \
                 "Write a short poem about the sea, the wind and a lighthouse keeper who waits all night."; do
            r=$(TSAN_OPTIONS="halt_on_error=0" "$d/build/model" -H "$q" 8 2>&1 | grep -c "WARNING: ThreadSanitizer" || true)
            reports=$((reports + r))
        done
        if [ "$reports" -eq 0 ]; then echo "PASS $t cores=$n tsan reports=0"
        else echo "FAIL $t cores=$n tsan reports=$reports"; fail=1; fi
    done
done
exit $fail
