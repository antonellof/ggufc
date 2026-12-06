#!/bin/sh
# The legs kernel image (runtime/robot, no model) in QEMU against the same legs on the
# host built with the image's math (rt.c): the body (dog.py, lockstep) gets five intents
# over 40 s; the states and camera frames of both runs must be identical (sha256), and
# the legs must reach every goal without a fall.
#   tests/brain/legs.sh [menagerie dir]     (needs: pip install mujoco, ld.lld, QEMU)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MEN=${1:-${GGUFC_MENAGERIE:?give the mujoco_menagerie directory}}
PY=${PYTHON:-python3}
ACCEL=${ACCEL:-hvf}
R=${OUT:-out/legs-gate}
mkdir -p "$R"
make -s -C "$ROOT/runtime/robot"
cc -std=c99 -O2 "$HERE/bbhost.c" -o "$R/bbhost"
cc -std=c99 -O2 -shared -fPIC "$HERE/bblib.c" -o "$R/libbb.so"
I="1:FETCH BALL,12:GO PERSON,22:TURN LEFT,26:COME BACK,36:SIT"
body() { GGUFC_BBLIB="$R/libbb.so" $PY "$HERE/dog.py" "$R/$1.mem" --seconds 40 --lockstep --menagerie "$MEN" --intents "$I" --json "$R/$1.json" >/dev/null; }
"$R/bbhost" init "$R/img.mem" 4194304 >/dev/null
qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp 1 -m 260M -display none -serial file:"$R/img.txt" -no-reboot \
    -object memory-backend-ram,id=ram0,size=256M -object memory-backend-file,id=bb0,size=4M,mem-path="$R/img.mem",share=on \
    -numa node,nodeid=0,memdev=ram0,cpus=0 -numa node,nodeid=1,memdev=bb0 \
    -kernel "$ROOT/runtime/robot/build/legs.img" -append "bb=0x50000000 shutdown=1" &
Q=$!
body img
wait $Q
"$R/bbhost" init "$R/host.mem" 4194304 >/dev/null
"$ROOT/runtime/robot/build/legs_host" "$R/host.mem" > "$R/host.txt" &
L=$!
body host
wait $L
$PY - "$R" <<'PY'
import json, sys
r = sys.argv[1]
a, b = (json.load(open(f"{r}/{n}.json")) for n in ("img", "host"))
said = open(f"{r}/img.txt", errors="replace").read()
checks = {
    "image and host identical (sha256)": a["sha256"] == b["sha256"],
    "no fall": not a["fell"],
    "reached the ball, turned, sat": all(s in said for s in ("reached the ball", "turned", "sitting")),
    "image powered off when the body went down": "the body is down" in said,
}
for k, v in checks.items():
    print(("ok   " if v else "FAIL ") + k)
ok = all(checks.values())
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
