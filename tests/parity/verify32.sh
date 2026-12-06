#!/bin/sh
# Generated code against the 32 prompt references (ref32.sh), both models, F32 and
# the quantizations in QUANTS (default q8_0), generic and NEON targets. Results in results/p32-<model>-<wtype>-<isa>.json.
#   MODELS=<dir with the GGUF files> [QUANTS="q8_0 q4_k_m"] [WTYPES=<all types>] [ONLY="llama3.2"] [SET=96] ./verify32.sh
# SET=96: the confirmation set (ref32.sh with SET=96), results/p96-*.json.
set -u
cd "$(dirname "$0")/../.."
export GGUFC_PYTHON=${GGUFC_PYTHON:-$PWD/.venv/bin/python}
MODELS=${MODELS:-$HOME/Dev/ggufc-ref/models}
G=target/release/ggufc
SET=${SET:-32}
cargo build --release -q
for m in "smollm2 smollm2-135m-instruct" "qwen2.5 qwen2.5-0.5b-instruct" "llama3.2 llama-3.2-1b-instruct" "qwen3asr qwen3-asr-0.6b" "vjev vjev-0.8b"; do
    set -- $m
    case " ${ONLY:-$1} " in *" $1 "*) ;; *) continue ;; esac
    for w in ${WTYPES:-f32 ${QUANTS:-q8_0}}; do
        for t in generic neon; do
            d=out/p$SET-$1-$w-$t
            $G convert "$MODELS/$2-$w.gguf" --target targets/host-$t.toml --ctx 2048 -o "$d" >/dev/null || exit 1
            r=$($G verify "$d" --tag $w --ref tests/parity/out/p$SET/$1 --json tests/parity/results/p$SET-$1-$w-$t.json 2>&1 | grep -E "^(PASS|FAIL)")
            echo "$1 $w $t: $r"
        done
    done
done
