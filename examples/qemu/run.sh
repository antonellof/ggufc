#!/bin/sh
# Boot a model as an arm64 kernel in QEMU: no Linux, no libc, the model is the kernel.
#   ./examples/qemu/run.sh path/to/model.gguf ["question"] [cores]
# Run from the repository root. Needs Rust, clang, ld.lld, llvm-objcopy and
# qemu-system-aarch64. On an Apple silicon Mac QEMU uses HVF; on an arm64 Linux host
# set ACCEL=kvm; on any other host ACCEL=tcg (slow: emulated CPU).
set -eu
GGUF=${1:?usage: run.sh <model.gguf> ["question"] [cores]}
QUESTION=${2:-What is the capital of France?}
CORES=${3:-1}
ACCEL=${ACCEL:-hvf}
CPU=host
[ "$ACCEL" = tcg ] && CPU=cortex-a76
OUT=out/qemu-example

cargo build --release -q
./target/release/ggufc convert "$GGUF" --target targets/qemu-virt.toml --ctx 1024 --cores "$CORES" -o "$OUT"
./target/release/ggufc image "$OUT" >/dev/null

# The image reads its arguments from the kernel command line, answers on the serial
# console and powers the VM off (shutdown=1). Without prompt= it reads questions from
# the console instead.
qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu "$CPU" -smp "$CORES" -m 1G -nographic -no-reboot \
    -kernel "$OUT/build/image/model.img" \
    -append "max_tokens=128 shutdown=1 prompt=$QUESTION"
