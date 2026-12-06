#!/bin/sh
# The robot dog's body (MuJoCo, tests/brain/dog.py) and a stand-in motor area
# (tests/brain/motor_host.c with runtime/robot/gait.h) connected only through the
# blackboard, in lockstep: the dog stands, walks, turns left while walking, walks on.
# Gate: it never falls, walks at least 1.5 m and turns at least 60 degrees, sends a
# camera frame every 100 ms, and a second run gives the same states and frames, byte
# for byte (sha256). Then one run in real time (the body does not wait for the motor).
#   tests/brain/dog.sh [menagerie dir]     (needs: pip install mujoco)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
MEN=${1:-${GGUFC_MENAGERIE:?give the mujoco_menagerie directory}}
PY=${PYTHON:-python3}
R=${OUT:-out/dog-gate}
mkdir -p "$R"
CF="-std=c99 -Wall -Wextra -Wpedantic -Werror -O2"
cc $CF "$HERE/bbhost.c" -o "$R/bbhost"
cc $CF "$HERE/motor_host.c" -o "$R/motor_host" -lm
cc $CF -shared -fPIC "$HERE/bblib.c" -o "$R/libbb.so"
SCRIPT="1:0.6:0,4:0.4:0.6,7:0.6:0"
SECONDS_=10
run() { # run NAME [--lockstep]
    "$R/bbhost" init "$R/$1.mem" 4194304 >/dev/null
    "$R/motor_host" "$R/$1.mem" "$SCRIPT" $SECONDS_ & mp=$!
    GGUFC_BBLIB="$R/libbb.so" $PY "$HERE/dog.py" "$R/$1.mem" --seconds $SECONDS_ --menagerie "$MEN" --json "$R/$1.json" $2 >/dev/null
    wait $mp
    cat "$R/$1.json"; echo
}
run a --lockstep
run b --lockstep
run rt ""
$PY - "$R" <<'PY'
import json, math, sys
r = sys.argv[1]
a, b, rt = (json.load(open(f"{r}/{n}.json")) for n in ("a", "b", "rt"))
dist = math.hypot(a["pos"][0], a["pos"][1])
checks = {
    "no fall": not a["fell"],
    f"walked {dist:.2f} m >= 1.5": dist >= 1.5,
    f"turned {a['yaw_deg']:.0f} deg >= 60": a["yaw_deg"] >= 60,
    f"{a['frames']} camera frames": a["frames"] == a["steps"] // 5 + 1,
    "second run identical (sha256)": a["sha256"] == b["sha256"],
    f"real time: {rt['seconds']} s simulated in {rt['wall_s']} s, no fall": not rt["fell"] and rt["wall_s"] < rt["seconds"] * 1.1,
}
for k, v in checks.items():
    print(("ok   " if v else "FAIL ") + k)
ok = all(checks.values())
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
