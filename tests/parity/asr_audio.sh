#!/bin/sh
# The speech to text parity set: the sentences of prompts-asr.txt spoken by a Soprano
# build (s00 .. s30), plus llama.cpp's sample recording (m00), as float32 16 kHz files
# in out/asr/audio32; then llama.cpp's reference output for each (llama_asr) in
# out/asr/ref32.
#   SAY=<soprano build dir> [MODELS=<dir>] ./asr_audio.sh
set -eu
cd "$(dirname "$0")"
MODELS=${MODELS:-$HOME/Dev/ggufc-ref/models}
LLAMA_DIR=${LLAMA_DIR:-$HOME/Dev/ggufc-ref/llama.cpp}
A=out/asr/audio32
mkdir -p $A out/asr/ref32
make -s llama_asr
i=0
while IFS= read -r line; do
    f=$(printf "%s/s%02d" $A $i)
    "$SAY/build/model" -s "$line" $f.wav >/dev/null 2>&1
    ffmpeg -loglevel error -y -i $f.wav -ar 16000 -ac 1 -f f32le $f.f32
    i=$((i + 1))
done < prompts-asr.txt
ffmpeg -loglevel error -y -i "$LLAMA_DIR/tools/mtmd/test-2.mp3" -ar 16000 -ac 1 -f f32le $A/m00.f32
for f in $A/*.f32; do
    s=$(basename $f .f32)
    ./llama_asr "$MODELS/Qwen3-ASR-0.6B-Q8_0.gguf" "$MODELS/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf" $f out/asr/ref32/$s 256 1 2>/dev/null
    echo "$s: $(cat out/asr/ref32/$s.txt)"
done
