#!/bin/sh
# The voice agent on the kernel image: a build with a speech recognizer and a TTS model
# next to the chat model (convert --hear ... --voice ...) boots in QEMU, takes a
# recorded question (QEMU's loader puts the samples in RAM: audio=ADDR,N), answers it
# and speaks the answer (voice=1) through virtio-sound, which QEMU records to a WAV
# file. Against the hosted freestanding build of the same output (same generated code
# and flags; <hosted dir> if given, else <generated dir>):
#   heard   the recognizer's ids equal model -L,
#   answer  the ids and logits CRC-32 equal model -I on the transcript,
#   voice   the audio equals model -s on each sentence of the answer, sample for sample.
#   tests/image/agent.sh <generated dir> [hosted dir] [recordings...]
set -eu
D=${1:?usage: agent.sh <generated dir> [hosted dir] [recordings...]}
H=${2:-$D}
[ $# -ge 2 ] && shift 2 || shift 1
HERE=$(cd "$(dirname "$0")" && pwd)
A=$HERE/../parity/out/asr/audio32
[ $# -gt 0 ] || set -- "$A/s02.f32" "$A/s00.f32" "$A/s06.f32"
ACCEL=${ACCEL:-hvf}
MEM=${MEM:-3G}
N=${N_GEN:-64}
ADDR=0xF0000000
SMP=$(sed -n 's/^#define M_CORES //p' "$D/model.h")
[ -d "$D/hear" ] && [ -d "$D/voice" ] || { echo "$D needs hear/ and voice/: convert with --hear and --voice" >&2; exit 1; }
make -s -C "$H" FREESTANDING=1 >/dev/null
make -s -C "$D" image >/dev/null
R=$D/build/agent
mkdir -p "$R"
fail=0
for f in "$@"; do
    name=$(basename "$f" .f32)
    samples=$(($(wc -c < "$f") / 4))
    rm -f "$R/$name.wav"
    timeout 600 qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp "$SMP" -m "$MEM" -nographic -no-reboot \
        -global virtio-mmio.force-legacy=false \
        -audiodev wav,id=snd0,path="$R/$name.wav",out.frequency=32000,out.channels=2,out.format=s16 \
        -device virtio-sound-device,audiodev=snd0,streams=1 \
        -device loader,file="$f",addr=$ADDR,force-raw=on \
        -kernel "$D/build/image/model.img" -append "hash=1 shutdown=1 voice=1 max_tokens=$N audio=$ADDR,$samples" 2>/dev/null |
        tr -d '\r' > "$R/$name.txt"
    "$H/build/fs/model" -L "$f" > "$R/$name.heard" 2>/dev/null
    heard=$(sed -n 's/^heard: //p' "$R/$name.heard")
    printf '%s\n' "$heard" | "$H/build/fs/model" -I "$N" > "$R/$name.hosted" 2>/dev/null
    python3 - "$R" "$name" "$H/build/fs/model" <<'PY' || fail=1
import subprocess, sys
r, name, model = sys.argv[1:]
img = open(f"{r}/{name}.txt").read().splitlines()
heard = open(f"{r}/{name}.heard").read().splitlines()
hosted = open(f"{r}/{name}.hosted").read().splitlines()
def pick(lines, *keys):
    return [l.removeprefix("> ") for l in lines if l.removeprefix("> ").startswith(keys)]
ok_heard = pick(img, "heard_ids:") == pick(heard, "heard_ids:") and pick(img, "heard_ids:") != []
ok_answer = pick(img, "ids:", "logits_crc32:") == pick(hosted, "ids:", "logits_crc32:") and pick(hosted, "ids:") != []
# the answer as the image's speak() splits it: at . ! ? : ; before a space or the end,
# and at newlines; pieces without a letter or digit are not spoken
text = "\n".join(hosted[:hosted.index(pick(hosted, "ids:")[0])]) if ok_answer else ""
sents, cur = [], ""
for i, c in enumerate(text):
    nxt = text[i + 1] if i + 1 < len(text) else ""
    end = (c in ".!?:;" and nxt in ("", " ", "\n")) or c == "\n" or len(cur) == 1022
    if c != "\n" and not (cur == "" and c == " "):
        cur += c
    if end and cur:
        sents.append(cur)
        cur = ""
if cur:
    sents.append(cur)
sents = [s for s in sents if any(ch.isascii() and ch.isalnum() for ch in s)]
def pcm(path, ch):
    b = open(path, "rb").read()
    d = b[b.find(b"data") + 8:]
    return [int.from_bytes(d[k:k + 2], "little", signed=True) for k in range(0, len(d) - 2 * ch + 1, 2 * ch)]
want = []
for k, s in enumerate(sents):
    w = f"{r}/{name}-hosted-{k}.wav"
    subprocess.run([model, "-s", s, w], check=True, capture_output=True)
    want += pcm(w, 1)
got = pcm(f"{r}/{name}.wav", 2)  # QEMU records stereo; the left channel
ok_voice = want == got and want != []
said = next((l for l in heard if l.startswith("heard: ")), "heard: ?")[7:]
print(f"{name}: heard {'equal' if ok_heard else 'DIFFERENT'}, answer {'equal' if ok_answer else 'DIFFERENT'}, "
      f"voice {'equal' if ok_voice else 'DIFFERENT'} ({len(got)} samples, {len(sents)} sentences)\n  Q: {said}\n  A: {text}")
sys.exit(0 if ok_heard and ok_answer and ok_voice else 1)
PY
done
[ $fail = 0 ] && echo "PASS: $# spoken questions heard, answered and spoken bit identical to hosted (files in $R)" || { echo "FAIL (files in $R)"; exit 1; }
