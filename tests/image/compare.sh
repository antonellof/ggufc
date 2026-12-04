#!/bin/sh
# The kernel image against the hosted build of the same generated directory: same
# questions, greedy, the generated ids and a CRC32 chained over the logits of every
# step must be bit identical. The hosted side is the FREESTANDING=1 build (same rt.c
# math as the image) with the same compiler and flags.
#
#   tests/image/compare.sh <generated dir> [n_gen] [results dir]
#   INITRD=1 tests/image/compare.sh ...   the image without weights, weights.bin as initrd
#
# Needs qemu-system-aarch64 with HVF (macOS) or KVM, and the image built (ggufc image).
# Serial transcripts and the summary go to <results dir> (default tests/image/results).
set -eu
D=${1:?usage: compare.sh <generated dir> [n_gen] [results dir]}
N=${2:-128}
HERE=$(cd "$(dirname "$0")" && pwd)
R=${3:-$HERE/results}
NAME=$(basename "$D")
ACCEL=${ACCEL:-hvf}
# one virtual CPU per core the model was built for (M_CORES in model.h)
SMP=$(sed -n 's/^#define M_CORES //p' "$D/model.h")
if [ "${INITRD:-0}" = 1 ]; then
    IMG=$D/build/image-initrd/model.img; EXTRA="-initrd $D/weights.bin"; MODE=initrd
else
    IMG=$D/build/image/model.img; EXTRA=""; MODE=linked
fi
NAME=$NAME-$MODE
mkdir -p "$R/$NAME"
make -s -C "$D" FREESTANDING=1 >/dev/null
[ -f "$IMG" ] || { echo "build the image first: make -C $D image image-initrd" >&2; exit 1; }
i=0; ok=0; bad=0
while IFS= read -r q; do
    [ -n "$q" ] || continue
    i=$((i + 1))
    t=$R/$NAME/q$i
    "$D/build/fs/model" -H "$q" "$N" > "$t.hosted.txt" 2>/dev/null
    qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp "$SMP" -m 1G -nographic -no-reboot \
        -kernel "$IMG" $EXTRA -append "hash=1 shutdown=1 max_tokens=$N prompt=$q" \
        < /dev/null | tr -d '\r' > "$t.serial.txt"
    h=$(grep -E '^(ids:|logits_crc32:)' "$t.hosted.txt")
    s=$(grep -E '^(ids:|logits_crc32:)' "$t.serial.txt")
    if [ -n "$h" ] && [ "$h" = "$s" ]; then
        ok=$((ok + 1))
    else
        bad=$((bad + 1)); echo "DIFFER q$i: $q"
    fi
done < "$HERE/questions.txt"
echo "$NAME: $i questions, $ok bit identical, $bad differ"
printf '{"dir": "%s", "questions": %d, "n_gen": %d, "identical": %d, "differ": %d, "accel": "%s"}\n' \
    "$NAME" "$i" "$N" "$ok" "$bad" "$ACCEL" > "$R/$NAME/summary.json"
[ "$bad" -eq 0 ]
