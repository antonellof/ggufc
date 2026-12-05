#!/bin/sh
# The driving demo's gates on a decision build (convert --decide, an image target such
# as targets/qemu-virt-3g.toml, 256x256 frames):
#   recorded  lockstep drives of the hosted freestanding build (same math as the image)
#             and of the kernel image in QEMU are bit identical (compare.py)
#   realtime  real time drives, hosted (build/model) and image: no crash, no late reply;
#             decision and reflex latency p50 / p99 / max reported
#   tests/drive/drive.sh <generated dir> [lockstep ticks, default 8] [results dir]
# Needs qemu-system-aarch64 with HVF (macOS) or KVM (ACCEL=kvm) and Python with numpy
# and Pillow ($PY, default python3).
set -eu
D=${1:?usage: drive.sh <generated dir> [lockstep ticks] [results dir]}
L=${2:-8}
HERE=$(cd "$(dirname "$0")" && pwd)
R=${3:-$HERE/results}
PY=${PY:-python3}
ACCEL=${ACCEL:-hvf}
RUNS=$D/build/drive
mkdir -p "$R" "$RUNS"
make -s -C "$D" >/dev/null
make -s -C "$D" FREESTANDING=1 >/dev/null
make -s -C "$D" image >/dev/null
fail=0
$PY "$HERE/sim.py" --hosted "$D/build/fs/model" --lockstep "$L" --out "$RUNS/hosted-ls$L" >/dev/null
$PY "$HERE/sim.py" --image "$D" --accel "$ACCEL" --lockstep "$L" --out "$RUNS/image-ls$L" >/dev/null
$PY "$HERE/compare.py" "$RUNS/hosted-ls$L" "$RUNS/image-ls$L" --json "$R/recorded-ls$L.json" || fail=1
for m in hosted image; do
    if [ $m = hosted ]; then a="--hosted $D/build/model"; else a="--image $D --accel $ACCEL"; fi
    $PY "$HERE/sim.py" $a --out "$RUNS/$m-rt" > "$R/realtime-$m.json"
    $PY - "$R/realtime-$m.json" $m <<'PYEOF' || fail=1
import json, sys
s = json.load(open(sys.argv[1]))
d, r = s["decision_ms"], s["reflex_us"]
ok = not s["crashed"] and s["late_replies"] == 0
print(f"{'PASS' if ok else 'FAIL'} realtime {sys.argv[2]}: {s['sim_s']} s, end {s['s']} m, crashed {s['crashed']}, late replies {s['late_replies']}, "
      f"decisions {s['decisions']}: p50 {d['p50']:.1f} p99 {d['p99']:.1f} max {d['max']:.1f} ms (first {s['first_decision_ms']:.1f}); "
      f"reflex p50 {r['p50']:.0f} p99 {r['p99']:.0f} max {r['max']:.0f} us; ready after {s['ready_s']} s")
sys.exit(0 if ok else 1)
PYEOF
done
exit $fail
