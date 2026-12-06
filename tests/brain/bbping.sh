#!/bin/sh
# The blackboard shared by kernel images in separate VMs and a host program: one file,
# mapped by QEMU into each VM as a memory node of its own (a NUMA node backed by
# memory-backend-file,share=on, right after the VM's RAM) and by tests/brain/bbhost.c on
# the host. Two images post events as speech and cortex (bbping=), the host as the body;
# each must read all the others' events, in order, none lost.
#   tests/brain/bbping.sh <generated image dir> [events]
set -eu
D=${1:?usage: bbping.sh <generated image dir> [events]}
N=${2:-30}
HERE=$(cd "$(dirname "$0")" && pwd)
ACCEL=${ACCEL:-hvf}
SMP=$(sed -n 's/^#define M_CORES //p' "$D/model.h")
R=$D/build/bbping
mkdir -p "$R"
cc -std=c99 -Wall -Wextra -Wpedantic -Werror -O2 "$HERE/bbhost.c" -o "$R/bbhost"
make -s -C "$D" image >/dev/null
"$R/bbhost" init "$R/bb.mem" 4194304
vm() { # vm AREA
    qemu-system-aarch64 -M virt -accel "$ACCEL" -cpu host -smp "$SMP" -m 3076M -nographic -no-reboot \
        -object memory-backend-ram,id=ram0,size=3G \
        -object memory-backend-file,id=bb0,size=4M,mem-path="$R/bb.mem",share=on \
        -numa node,nodeid=0,memdev=ram0,cpus=0-$((SMP - 1)) -numa node,nodeid=1,memdev=bb0 \
        -kernel "$D/build/image/model.img" -append "bb=0x100000000 bbping=$1,$N shutdown=1" 2>&1 | tr -d '\r' > "$R/vm$1.txt"
}
vm 0 & P0=$!
vm 1 & P1=$!
"$R/bbhost" ping "$R/bb.mem" 4 "$N" > "$R/host.txt" || true
wait $P0 $P1
fail=0
for f in "$R/vm0.txt" "$R/vm1.txt" "$R/host.txt"; do
    line=$(grep '^bb: done' "$f" || echo "bb: no result")
    echo "$(basename "$f" .txt): $line"
    for other in speech cortex body; do
        case $f in */vm0.txt) [ $other = speech ] && continue ;; */vm1.txt) [ $other = cortex ] && continue ;; */host.txt) [ $other = body ] && continue ;; esac
        echo "$line" | grep -q "$other read $N lost 0" || fail=1
    done
    echo "$line" | grep -q "OUT OF ORDER" && fail=1
done
if [ $fail = 0 ]; then echo "PASS: 2 images and the host read each other's $N events, in order, none lost (files in $R)"; else echo "FAIL (files in $R)"; exit 1; fi
