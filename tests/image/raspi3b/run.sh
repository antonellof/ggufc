#!/bin/sh
# The ns16550 console driver without hardware: QEMU raspi3b (TCG, slow), one question,
# then the same question on the hosted build of the same directory; the ids and the
# logits CRC must match. (No PSCI on the raspi machines: the script stops QEMU after
# the answer.) MACHINE=raspi4b runs the Raspberry Pi 4 board profile targets/raspi4.toml
# in QEMU's raspi4b instead (its UART is above the RAM the device tree gives); with
# CORES=4 the image releases the other cores through the spin table (raspi4b-smp.dts),
# as on the Pi's firmware.
#   [MACHINE=raspi4b [CORES=4]] tests/image/raspi3b/run.sh <model.gguf>
set -eu
cd "$(dirname "$0")/../../.."
H=tests/image/raspi3b
MACHINE=${MACHINE:-raspi3b}
PROFILE=$H/raspi3b-ns16550.toml
[ "$MACHINE" = raspi4b ] && PROFILE=targets/raspi4.toml
CORES=${CORES:-1}
DTS=$H/raspi3b.dts
[ "$CORES" -gt 1 ] && DTS=$H/raspi4b-smp.dts
D=out/img-$MACHINE-c$CORES
Q="What is the capital of France?"
cargo build --release -q
target/release/ggufc convert "$1" --target $PROFILE --ctx 256 --cores $CORES -o $D >/dev/null
make -s -C $D image FREESTANDING=1 all >/dev/null
dtc -I dts -O dtb -o $D/raspi3b.dtb $DTS
log=$D/raspi3b-serial.txt
: > $log
qemu-system-aarch64 -M $MACHINE -accel tcg,thread=multi -nographic -serial null -serial file:$log -monitor none \
    -dtb $D/raspi3b.dtb -kernel $D/build/image/model.img -append "max_tokens=8 hash=1 prompt=$Q" &
pid=$!
i=0
while ! grep -q '^logits_crc32:' $log && [ $i -lt 900 ]; do sleep 1; i=$((i + 1)); done
kill $pid 2>/dev/null || true
img=$(tr -d '\r' < $log | awk '/^ids:/ { p = 1 } p { print } /^logits_crc32:/ { exit }')
host=$($D/build/fs/model -H "$Q" 8 2>/dev/null | tail -2)
echo "image: $img"
echo "host:  $host"
[ -n "$img" ] && [ "$img" = "$host" ] && echo PASS || { echo FAIL; exit 1; }
