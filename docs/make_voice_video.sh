#!/bin/sh
# Puts the sound QEMU recorded during docs/demo-voice.tape under the terminal recording
# (docs/align_voice.py places it), and writes docs/demo-voice.mp4.
#   vhs docs/demo-voice.tape && docs/make_voice_video.sh
set -eu
cd "$(dirname "$0")/.."
D=out/demo-voice
make -s -C $D FREESTANDING=1 >/dev/null
# the /say line of the tape, spoken by the hosted build one sentence at a time
n=0
for s in "The model is the kernel." "And now it can speak."; do
    $D/build/fs/model -s "$s" out/demo-say.wav 2>/dev/null
    n=$((n + ($(wc -c < out/demo-say.wav) - 44) / 2))
done
python3 docs/align_voice.py out/demo-voice-video.mp4 out/demo-voice.wav $n out/demo-voice-aligned.wav
ffmpeg -v error -y -i out/demo-voice-video.mp4 -i out/demo-voice-aligned.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 128k -shortest docs/demo-voice.mp4
ls -l docs/demo-voice.mp4
