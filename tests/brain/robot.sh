#!/bin/sh
# The robot dog with three brain areas, each its own kernel image in its own QEMU VM,
# and the body (MuJoCo, dog.py), all connected only through the blackboard file:
#   legs   runtime/robot/build/legs.img (no model): intent -> walking
#   brain  Llama 3.2 1B image built with -DM_AREA_BRAIN: heard + scene -> intent + reply
#   ears   speech recognizer + voice image (talk=1 ears=1): microphone -> heard, reply -> sound
#   tests/brain/robot.sh BRAIN_DIR EARS_DIR MIC.f32 SECONDS OUT [dog.py options]
set -eu
BRAIN=$1 EARS=$2 MIC=$3 SECS=$4 R=$5
shift 5
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
ACCEL=${ACCEL:-hvf}
PY=${PYTHON:-python3}
MEN=${GGUFC_MENAGERIE:?give the mujoco_menagerie directory}
mkdir -p "$R"
cc -std=c99 -O2 "$HERE/bbhost.c" -o "$R/bbhost"
cc -std=c99 -O2 -shared -fPIC "$HERE/bblib.c" -o "$R/libbb.so"
rm -f "$R/legs.txt" "$R/brain.txt" "$R/ears.txt" "$R/voice.wav"
"$R/bbhost" init "$R/bb.mem" 4194304 >/dev/null
rm -f "$R/body.json"
GGUFC_BBLIB="$R/libbb.so" $PY "$HERE/bbwatch.py" "$R/bb.mem" "$R/watch.jsonl" "$R/body.json" \
    legs="$R/legs.txt" brain="$R/brain.txt" ears="$R/ears.txt" &
WATCH=$!
BB="-object memory-backend-file,id=bb0,size=4M,mem-path=$R/bb.mem,share=on"
now() { $PY -c 'import time; print(f"{time.time():.3f}")'; }
echo "legs $(now)" > "$R/clock.txt"
qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp 1 -m 260M -display none -serial file:"$R/legs.txt" -no-reboot \
    -object memory-backend-ram,id=ram0,size=256M $BB \
    -numa node,nodeid=0,memdev=ram0,cpus=0 -numa node,nodeid=1,memdev=bb0 \
    -kernel "$ROOT/runtime/robot/build/legs.img" -append "bb=0x50000000 shutdown=1" 2>"$R/legs.err" &
SMP=$(sed -n 's/^#define M_CORES //p' "$BRAIN/model.h")
echo "brain $(now)" >> "$R/clock.txt"
qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp "$SMP" -m 3076M -display none -serial file:"$R/brain.txt" -no-reboot \
    -object memory-backend-ram,id=ram0,size=3G $BB \
    -numa node,nodeid=0,memdev=ram0,cpus=0-$((SMP - 1)) -numa node,nodeid=1,memdev=bb0 \
    -kernel "$BRAIN/build/image/model.img" -append "bb=0x100000000 brain=1" 2>"$R/brain.err" &
until grep -q "ready" "$R/brain.txt" 2>/dev/null && grep -q "standing by" "$R/legs.txt" 2>/dev/null; do sleep 0.2; done
echo "body $(now)" >> "$R/clock.txt"
GGUFC_BBLIB="$R/libbb.so" $PY "$HERE/dog.py" "$R/bb.mem" --seconds "$SECS" --menagerie "$MEN" --json "$R/body.json" "$@" > "$R/body.txt" &
DOG=$!
sleep 1
N=$(($(wc -c < "$MIC") / 4))
echo "ears $(now)" >> "$R/clock.txt"
timeout $((SECS + 30)) qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp 1 -m 3076M -display none -serial file:"$R/ears.txt" -no-reboot \
    -global virtio-mmio.force-legacy=false \
    -object memory-backend-ram,id=ram0,size=3G $BB \
    -numa node,nodeid=0,memdev=ram0,cpus=0 -numa node,nodeid=1,memdev=bb0 \
    -audiodev wav,id=snd0,path="$R/voice.wav",out.frequency=32000,out.channels=2,out.format=s16 \
    -device virtio-sound-device,audiodev=snd0,streams=1 \
    -device loader,file="$MIC",addr=0xF0000000,force-raw=on \
    -kernel "$EARS/build/image/model.img" -append "bb=0x100000000 talk=1 ears=1 micfile=0xF0000000,$N" 2>"$R/ears.err" &
EARSP=$!
wait $DOG
kill $EARSP 2>/dev/null || true
sleep 3
pkill -f "mem-path=$R/bb.mem" 2>/dev/null || true
wait $WATCH
cat "$R/body.txt"
