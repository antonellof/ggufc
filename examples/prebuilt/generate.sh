#!/bin/sh
# Regenerates every ready-made example under examples/prebuilt/ from the GGUF files.
# The output is deterministic: the same GGUF, profile and ggufc version give the same
# bytes, so `git diff` after this script shows exactly what a compiler change did.
#   MODELS=<dir with the GGUF files> examples/prebuilt/generate.sh
# weights.bin is not kept in git (GitHub's 100 MB file limit): see README.md here.
set -eu
cd "$(dirname "$0")/../.."
MODELS=${MODELS:-models}
G=target/release/ggufc
cargo build --release -q
gen() { # <gguf> <profile> <name> [cores]
    d=examples/prebuilt/$3
    rm -rf "$d"
    $G convert "$MODELS/$1" --target "targets/$2.toml" --ctx 2048 --cores "${4:-1}" -o "$d" > "$d.log"
    mv "$d.log" "$d/convert.txt"
}
gen smollm2-135m-instruct-q4_k_m.gguf host-generic smollm2-135m-q4_k_m-portable-c
gen smollm2-135m-instruct-q4_k_m.gguf aarch64-neon-dotprod smollm2-135m-q4_k_m-arm64
gen smollm2-135m-instruct-q4_k_m.gguf qemu-virt smollm2-135m-q4_k_m-qemu 4
gen smollm2-135m-instruct-q4_k_m.gguf raspi4 smollm2-135m-q4_k_m-raspi4 4
gen smollm2-135m-instruct-q4_k_m.gguf rk3588 smollm2-135m-q4_k_m-rk3588 4
gen qwen2.5-0.5b-instruct-q4_k_m.gguf aarch64-neon-dotprod qwen2.5-0.5b-q4_k_m-arm64
gen qwen2.5-0.5b-instruct-q4_k_m.gguf qemu-virt qwen2.5-0.5b-q4_k_m-qemu 4
gen qwen2.5-0.5b-instruct-q4_k_m.gguf rk3588 qwen2.5-0.5b-q4_k_m-rk3588 4
