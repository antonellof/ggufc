#!/bin/sh
# Compile Qwen2.5-0.5B-Instruct (Q8_0) for this machine, build it and ask it a question.
#   ./examples/qwen2.5/run.sh path/to/qwen2.5-0.5b-instruct-q8_0.gguf ["question"] [target]
# Run from the repository root. Needs a Rust toolchain, a C compiler and make.
set -eu
GGUF=${1:?usage: run.sh <model.gguf> ["question"] [targets/<profile>.toml]}
QUESTION=${2:-What is the capital of France?}
TARGET=${3:-targets/host-neon.toml}
OUT=out/qwen2.5-example

cargo build --release -q
./target/release/ggufc convert "$GGUF" --target "$TARGET" --ctx 512 -o "$OUT"
./target/release/ggufc build "$OUT" >/dev/null

# The compiled model applies the chat template, tokenizes, generates greedily and
# prints the answer as text; timings go to stderr.
"$OUT/build/model" -p "$QUESTION" 128
