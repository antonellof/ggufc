#!/bin/sh
# Speech in on the kernel image: a speech recognizer build (convert --mmproj with an
# audio encoder, for a profile with enough RAM such as qemu-virt-3g) boots in QEMU.
#  1. Each recording (float32 16 kHz, NAME.f32) is put in guest RAM by QEMU's loader
#     and transcribed with audio=ADDR,N: the CRC-32 of the audio embeddings and the
#     generated ids must equal the hosted freestanding build's (model -A, model -ai).
#  2. listen=2 records 2 s from a virtio-sound input stream; QEMU's "none" audio
#     backend delivers silence, so the result must equal the hosted build on 32000
#     zero samples.
#   tests/image/hear.sh <generated dir> [recordings dir]
set -eu
D=${1:?usage: hear.sh <generated dir> [recordings dir]}
HERE=$(cd "$(dirname "$0")" && pwd)
A=${2:-$HERE/../parity/out/asr/audio32}
ACCEL=${ACCEL:-hvf}
MEM=${MEM:-3G}
ADDR=0xF0000000
SMP=$(sed -n 's/^#define M_CORES //p' "$D/model.h")
grep -q '^#define M_HEAR 1' "$D/model.h" || { echo "$D has no audio encoder: convert with --mmproj" >&2; exit 1; }
make -s -C "$D" FREESTANDING=1 >/dev/null
make -s -C "$D" image >/dev/null
R=$D/build/hear
mkdir -p "$R"
boot() { # boot arguments, extra QEMU options...
    args=$1
    shift
    timeout 600 qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp "$SMP" -m "$MEM" -nographic -no-reboot "$@" \
        -kernel "$D/build/image/model.img" -append "hash=1 shutdown=1 $args" 2>/dev/null | tr -d '\r'
}
hosted() { # recording -> "ids: ...", "embd_crc32: ... rows N"
    "$D/build/fs/model" -A "$1" "$R/h.embd" 2>/dev/null
    python3 -c "
import sys, zlib
b = open(sys.argv[1], 'rb').read()
print('ids: ' + sys.argv[3].strip())
print('embd_crc32: %08x rows %d' % (zlib.crc32(b), len(b) // 4 // int(sys.argv[2])))" "$R/h.embd" \
        "$(sed -n 's/^#define M_DIM //p' "$D/model.h")" "$("$D/build/fs/model" -ai "$1" 2>/dev/null | head -1)"
}
fail=0
n=0
for f in $(ls "$A"/*.f32 | head -"${COUNT:-8}"); do
    name=$(basename "$f" .f32)
    samples=$(($(wc -c < "$f") / 4))
    boot "audio=$ADDR,$samples" -device loader,file="$f",addr=$ADDR,force-raw=on > "$R/$name.txt"
    want=$(hosted "$f")
    got=$(grep -E '^(ids:|embd_crc32:)' "$R/$name.txt")
    if [ "$got" = "$want" ]; then
        echo "$name: equal  $(sed -n '/^embd_crc32/{n;p;}' "$R/$name.txt")"
    else
        echo "$name: DIFFERENT"; echo "  image:  $got"; echo "  hosted: $want"; fail=1
    fi
    n=$((n + 1))
done
python3 -c "open('$R/zeros.f32', 'wb').write(bytes(4 * 32000))"
boot "listen=2" -global virtio-mmio.force-legacy=false -audiodev none,id=snd0 \
    -device virtio-sound-device,audiodev=snd0,streams=2 > "$R/listen.txt"
want=$(hosted "$R/zeros.f32")
got=$(grep -E '^(ids:|embd_crc32:)' "$R/listen.txt")
if [ "$got" = "$want" ]; then echo "listen=2 (virtio-sound, silence): equal"; else echo "listen=2: DIFFERENT"; echo "  image:  $got"; echo "  hosted: $want"; fail=1; fi
[ $fail = 0 ] && echo "PASS: $n recordings and a virtio-sound capture, image bit identical to hosted (files in $R)" || { echo "FAIL (files in $R)"; exit 1; }
