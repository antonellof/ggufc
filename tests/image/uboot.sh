#!/bin/sh
# Stock U-Boot boots the image through the generated boot.scr: QEMU virt runs U-Boot
# (-bios), distro boot finds boot.scr on a virtio disk written by `ggufc sdcard`, the
# script loads model.img (and weights.bin as initrd with INITRD=1) and runs booti.
# The answer must be bit identical to the hosted build (ids and logits CRC).
#
#   UBOOT_BIN=<u-boot.bin for qemu_arm64> tests/image/uboot.sh <generated dir> [question]
#   INITRD=1 ...   the image without weights, weights.bin next to it on the disk
#
# Tested with Debian's u-boot-qemu 2025.01 (usr/lib/u-boot/qemu_arm64/u-boot.bin).
set -eu
D=${1:?usage: uboot.sh <generated dir> [question]}
Q=${2:-What is the capital of France?}
U=${UBOOT_BIN:?set UBOOT_BIN to a qemu_arm64 u-boot.bin}
ACCEL=${ACCEL:-hvf}
SMP=$(sed -n 's/^#define M_CORES //p' "$D/model.h")
GGUFC=${GGUFC:-target/release/ggufc}
DISK=$D/build/uboot-card.img
if [ "${INITRD:-0}" = 1 ]; then
    "$GGUFC" sdcard -o "$DISK" "$D/boot.scr" "$D/build/image-initrd/model.img" "$D/weights.bin" >/dev/null; MODE=initrd
else
    "$GGUFC" sdcard -o "$DISK" "$D/boot.scr" "$D/build/image/model.img" >/dev/null; MODE=linked
fi
make -s -C "$D" FREESTANDING=1 >/dev/null
# stop autoboot, set the bootargs, boot through distro boot
out=$( { sleep 1; printf '\r'; sleep 1
         printf 'setenv ggufc_args "max_tokens=32 hash=1 shutdown=1 prompt=%s"\r' "$Q"; sleep 1
         printf 'boot\r'
         # keep stdin open until QEMU exits (powered off by shutdown=1): a write then fails
         i=0; while [ $i -lt 120 ] && printf ' ' 2>/dev/null; do sleep 1; i=$((i + 1)); done; } |
    timeout 120 qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp "$SMP" -m 1G -nographic -no-reboot \
        -bios "$U" -drive if=none,id=d,format=raw,file="$DISK" -device virtio-blk-pci,drive=d 2>&1 |
    tr -d '\r' | awk '/^ids:/ { p = 1 } p { print } /^logits_crc32:/ { exit }' || true)
host=$("$D/build/fs/model" -H "$Q" 32 2>/dev/null | tail -2)
echo "u-boot $MODE: $out"
echo "host:          $host"
[ -n "$out" ] && [ "$out" = "$host" ] && echo PASS || { echo FAIL; exit 1; }
