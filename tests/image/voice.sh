#!/bin/sh
# Audio out on the kernel image: a chat + voice build (ggufc convert --voice) boots in
# QEMU with a virtio-sound device whose output QEMU records to a WAV file; the image
# speaks each line of <file> (one sentence each: /say splits sentences, -s does not)
# with /say. The recording must equal, sample for sample,
# the hosted freestanding build speaking the same lines (model -s, one line each).
#   tests/image/voice.sh <generated dir> [lines file]
set -eu
D=${1:?usage: voice.sh <generated dir> [lines file]}
HERE=$(cd "$(dirname "$0")" && pwd)
L=${2:-$HERE/voice-lines.txt}
ACCEL=${ACCEL:-hvf}
SMP=$(sed -n 's/^#define M_CORES //p' "$D/model.h")
[ -d "$D/voice" ] || { echo "$D has no voice/: convert with --voice" >&2; exit 1; }
make -s -C "$D" FREESTANDING=1 >/dev/null
make -s -C "$D" image >/dev/null
R=$D/build/voice
mkdir -p "$R"
rm -f "$R"/*.wav
i=0
while IFS= read -r line; do
    "$D/build/fs/model" -s "$line" "$R/hosted-$i.wav" 2>/dev/null
    i=$((i + 1))
done < "$L"
{ while IFS= read -r line; do echo "/say $line"; sleep 4; done < "$L"; echo "/off"; } |
    timeout 600 qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp "$SMP" -m 1G -nographic -no-reboot \
        -global virtio-mmio.force-legacy=false \
        -audiodev wav,id=snd0,path="$R/image.wav",out.frequency=32000,out.channels=2,out.format=s16 \
        -device virtio-sound-device,audiodev=snd0,streams=1 \
        -kernel "$D/build/image/model.img" -append "hash=1" 2>/dev/null | tr -d '\r' > "$R/serial.txt"
python3 - "$R" "$i" <<'PY'
import sys
r, n = sys.argv[1], int(sys.argv[2])
def pcm(path, ch):
    b = open(path, "rb").read()
    d = b[b.find(b"data") + 8:]
    return [int.from_bytes(d[k:k + 2], "little", signed=True) for k in range(0, len(d) - 2 * ch + 1, 2 * ch)]
hosted = [s for k in range(n) for s in pcm(f"{r}/hosted-{k}.wav", 1)]
image = pcm(f"{r}/image.wav", 2)  # QEMU records stereo; the left channel
ok = hosted == image
print(("PASS" if ok else "FAIL") + f": image audio {len(image)} samples, hosted {len(hosted)}, {'bit identical' if ok else 'different'} ({n} lines; files in {r})")
sys.exit(0 if ok else 1)
PY
