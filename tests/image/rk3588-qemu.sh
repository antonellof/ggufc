#!/bin/sh
# The RK3588 build emulated in QEMU, as far as stock QEMU can: QEMU has no RK3588
# machine, and no machine with RAM at 0 and a 16550 at 0xfeb50000 that boots without
# board firmware, so the memory map and the console stay QEMU virt's. What comes from
# targets/rk3588.toml unchanged: the ISA (NEON + dotprod, no i8mm), the compiler flags
# (-mcpu=cortex-a76) and the compute CPUs (MPIDR 0x400..0x700). QEMU runs:
#   - a Cortex-A76 CPU model (TCG), which faults on any instruction the A76 lacks, so
#     code generated for the RK3588 is checked on what the RK3588 implements (the Mac
#     has more: i8mm);
#   - 8 CPUs numbered as the RK3588's (-smp 8,clusters=8,cores=1: MPIDR 0x000..0x700);
#     the image boots on CPU 0x0 (an A55 on the chip), starts CPU 0x400 as its main
#     core with PSCI, parks the boot CPU and computes on the four "A76" CPUs.
# A conversation on the console must equal the hosted build of the same output (same
# code and flags, run on the Mac) bit for bit: ids and logits CRC-32 of every turn.
#   tests/image/rk3588-qemu.sh <model.gguf> [out dir] [questions file]
set -eu
G=${1:?usage: rk3588-qemu.sh <model.gguf> [out dir] [questions file]}
D=${2:-out/rk3588-qemu}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$HERE/../..
Q=${3:-$HERE/conversation.txt}
GGUFC=${GGUFC:-$ROOT/target/release/ggufc}
mkdir -p "$D"
P=$D.toml
sed -e 's/^name = .*/name = "rk3588-qemu"/' \
    -e 's/^console = .*/console = "pl011@0x09000000"/' \
    -e 's/^ram_base = .*/ram_base = 0x4000_0000/' \
    -e 's/^load_addr = .*/load_addr = 0x4020_0000/' \
    -e 's/^ram_bytes = .*/ram_bytes = 0x4000_0000/' "$ROOT/targets/rk3588.toml" > "$P"
for k in isa cflags cpus; do # the CPU side must be the board profile's
    [ "$(grep "^$k = " "$P")" = "$(grep "^$k = " "$ROOT/targets/rk3588.toml")" ] || { echo "profile key $k differs" >&2; exit 1; }
done
"$GGUFC" convert "$G" --target "$P" --ctx 1024 --cores 4 -o "$D" | tail -3
make -s -C "$D" image > /dev/null
ACCEL=tcg CPU=cortex-a76 SMP=8,clusters=8,cores=1 "$HERE/chat.sh" "$D" "$Q" "${N_GEN:-32}"
grep -o '"main_mpidr": "[^"]*"\|"cores": [0-9]*' "$D/build/chat/serial.txt" | sort -u | tr '\n' ' '
echo
