#!/bin/sh
# The driving demo video, out/demo-drive.mp4 (on YouTube: https://youtu.be/2g4YEBnGS2Y):
# the real time drive of the kernel image in QEMU that tests/drive/drive.sh recorded,
# rendered side by side with the car's console.
#   tests/drive/drive.sh <generated dir> && docs/make_drive_video.sh <generated dir>
set -eu
cd "$(dirname "$0")/.."
D=${1:?usage: make_drive_video.sh <generated dir>}
PY=${PY:-python3}
$PY tests/drive/video.py out/demo-drive.mp4 \
    "$D/build/drive/image-rt|kernel image on QEMU HVF: 6 model vCPUs + 1 reflex vCPU|The model is the kernel: arm64 image in QEMU (HVF)"
ls -l out/demo-drive.mp4
