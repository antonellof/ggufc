#!/bin/sh
# Compile SmolLM2-135M-Instruct (Q8_0) for this machine, build it and ask it a question.
#   ./examples/smollm2/run.sh path/to/smollm2-135m-instruct-q8_0.gguf ["question"] [target]
# Run from the repository root. Needs a Rust toolchain, a C compiler and make.
set -eu
GGUF=${1:?usage: run.sh <model.gguf> ["question"] [targets/<profile>.toml]}
QUESTION=${2:-What is the capital of France?}
TARGET=${3:-targets/host-neon.toml}
OUT=out/smollm2-example

cargo build --release -q
./target/release/ggufc convert "$GGUF" --target "$TARGET" --ctx 512 -o "$OUT"
./target/release/ggufc build "$OUT" >/dev/null

# The compiled model applies the chat template, tokenizes, generates greedily and
# prints the answer as text; timings go to stderr.
"$OUT/build/model" -p "$QUESTION" 128
