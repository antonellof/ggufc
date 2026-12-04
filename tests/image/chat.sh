#!/bin/sh
# A conversation on the kernel image's console against the hosted build: the questions
# of <file> (one per line) go to the image's serial input in QEMU as one conversation
# (the KV cache keeps the turns), then "/off". Each turn's generated ids and logits CRC32
# must equal the hosted build's `model -I` on the same questions.
#   tests/image/chat.sh <generated dir> [questions file] [n_gen]
set -eu
D=${1:?usage: chat.sh <generated dir> [questions file] [n_gen]}
HERE=$(cd "$(dirname "$0")" && pwd)
Q=${2:-$HERE/conversation.txt}
N=${3:-64}
ACCEL=${ACCEL:-hvf}
SMP=$(sed -n 's/^#define M_CORES //p' "$D/model.h")
make -s -C "$D" FREESTANDING=1 >/dev/null
[ -f "$D/build/image/model.img" ] || { echo "build the image first: make -C $D image" >&2; exit 1; }
R=$D/build/chat
mkdir -p "$R"
"$D/build/fs/model" -I "$N" < "$Q" > "$R/hosted.txt" 2>/dev/null
{ cat "$Q"; echo "/off"; } | timeout 600 qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp "$SMP" -m 1G -nographic -no-reboot \
    -kernel "$D/build/image/model.img" -append "hash=1 max_tokens=$N" | tr -d '\r' > "$R/serial.txt"
h=$(grep -E '^(ids:|logits_crc32:)' "$R/hosted.txt")
s=$(grep -E '^(> )?(ids:|logits_crc32:)' "$R/serial.txt" | sed 's/^> //')
turns=$(grep -c '^logits_crc32:' "$R/hosted.txt")
if [ -n "$h" ] && [ "$h" = "$s" ]; then
    echo "PASS: $turns turns bit identical (transcripts in $R)"
else
    echo "FAIL: transcripts in $R"
    exit 1
fi
