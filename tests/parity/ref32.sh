#!/bin/sh
# Reference logits for the 32 prompt parity sets (SmolLM2, Qwen2.5, Llama 3.2 1B, and the
# text decoder of Qwen3-ASR-0.6B, which has no F32 file: SKIP_F32=1):
# out/p32/<model>/{f32,<q>,<q>_alt} for each quantization q in QUANTS. <q> is the
# reference R (repack on, flash attention off); <q>_alt is the second configuration
# N with every optional kernel choice flipped (repack off, flash attention on),
# teacher forced on the ids of R, so the two configurations see the same history.
# <q>_norepack (repack off, flash attention off) calibrates the gate: compare.py
# puts it through the same tests as a build.
#   MODELS=<dir with the GGUF files> QUANTS="q8_0 q4_k_m" [ONLY="llama3.2"] ./ref32.sh
# SET=96 builds the confirmation set instead (prompts96*.txt, 96 prompts written after the
# gate was fixed, out/p96/): quantized references only, and only the top-1 ids of N and C.
set -eu
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODELS=${MODELS:-$HOME/Dev/ggufc-ref/models}
QUANTS=${QUANTS:-q8_0}
SET=${SET:-32}
if [ "$SET" = 96 ]; then SKIP_F32=1; TOP1=--top1-only; else TOP1=; fi
make -s llama_logits llama_logits_norepack
for m in "smollm2 smollm2-135m-instruct prompts$SET.txt" "qwen2.5 qwen2.5-0.5b-instruct prompts$SET-qwen2.txt" "llama3.2 llama-3.2-1b-instruct prompts$SET-llama3.txt" "qwen3asr qwen3-asr-0.6b prompts$SET-qwen2.txt" "vjev vjev-0.8b prompts$SET-qwen35.txt"; do
    set -- $m
    case " ${ONLY:-$1} " in *" $1 "*) ;; *) continue ;; esac
    out=out/p$SET/$1
    [ -n "${SKIP_F32:-}" ] || $PY ref_logits.py --model "$MODELS/$2-f32.gguf" --tag f32 --prompts "$3" --out "$out" ${HIDDEN:+--hidden}
    for q in $QUANTS; do
        $PY ref_logits.py --model "$MODELS/$2-$q.gguf" --tag $q --prompts "$3" --out "$out"
        LLAMA_FLASH_ATTN=1 $PY ref_logits.py --model "$MODELS/$2-$q.gguf" --tag ${q}_alt --prompts "$3" --out "$out" \
            --force-from $q --harness ./llama_logits_norepack $TOP1
        $PY ref_logits.py --model "$MODELS/$2-$q.gguf" --tag ${q}_norepack --prompts "$3" --out "$out" \
            --force-from $q --harness ./llama_logits_norepack $TOP1
    done
done
echo "ref32 done"
