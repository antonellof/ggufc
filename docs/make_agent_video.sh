#!/bin/sh
# docs/demo-agent.mp4: the voice agent demo with sound. Builds the image, has the TTS
# model speak the question (16 kHz float32, what the image is given), records the
# terminal with vhs (docs/demo-agent.tape, which boots the image in QEMU), then puts the
# question and the answer QEMU recorded under the video (docs/align_agent.py).
set -eu
cd "$(dirname "$0")/.."
export PATH=$PWD/target/release:/opt/homebrew/opt/lld@22/bin:/opt/homebrew/opt/llvm/bin:$PATH
D=out/demo-agent
Q="What is the capital of Italy? Answer in one short sentence."
ggufc convert models/qwen2.5-0.5b-instruct-q4_k_m.gguf --voice models/soprano-1.1-80m-f32.gguf --mmproj models/mmproj-soprano-1.1-80m-f32.gguf \
    --hear models/Qwen3-ASR-0.6B-Q8_0.gguf --hear-mmproj models/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf \
    --target targets/qemu-virt-3g.toml --ctx 1024 --cores 4 -o $D > /dev/null
ggufc image $D > /dev/null
make -s -C $D > /dev/null
$D/build/model -s "$Q" out/demo-agent-q32.wav 2> /dev/null
ffmpeg -v error -y -i out/demo-agent-q32.wav -ar 16000 -ac 1 -f f32le out/demo-agent-q.f32
vhs docs/demo-agent.tape
${PYTHON:-python3} docs/align_agent.py out/demo-agent-video.mp4 out/demo-agent-q.f32 out/demo-agent.wav out/demo-agent-aligned.wav
ffmpeg -v error -y -i out/demo-agent-video.mp4 -i out/demo-agent-aligned.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 128k -shortest docs/demo-agent.mp4
ls -l docs/demo-agent.mp4
