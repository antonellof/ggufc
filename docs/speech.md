# Speech

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)

Speech output (Soprano), speech input (Qwen3-ASR), the three combined as a voice agent, and real-time voice chat. All state is static and its size is printed by the compiler.

## Speech output

`ggufc convert soprano.gguf --mmproj mmproj-soprano.gguf` also compiles Soprano's audio decoder (Vocos: ConvNeXt blocks and an inverse STFT) into the same project. `m_voice_push` takes one hidden state per generated token and returns 32 kHz PCM as soon as a chunk is ready (`--voice-chunk`, 8 frames by default); `m_voice_end` flushes the rest. Streaming gives bit for bit the same audio as decoding the whole utterance at once, and its state is one static `m_voice` whose size the compiler prints. On the 8 test utterances its accuracy against a float64 reference is not worse than llama.cpp's. `ggufc convert chat.gguf --voice soprano.gguf --mmproj mmproj-soprano.gguf` puts a chat model and the TTS model in one program: the chat demo speaks with `/say <text>` and `/voice` (every answer), and the kernel image plays through a virtio-sound device (`voice=1` boot argument). `model -s "text" out.wav` writes speech to a file.

## Speech input

`ggufc convert Qwen3-ASR-0.6B-Q8_0.gguf --mmproj mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` compiles a speech recognizer: the Qwen3 text decoder and its audio encoder (log-mel front end, three convolutions, an 18-layer transformer, the projector) in one project. `m_hear_encode` turns up to 30 s of 16 kHz PCM (`--hear-max-s`) into rows that `m_eval_embd` feeds to the decoder in place of token embeddings; the encoder state is one static `m_hear` whose size the compiler prints. `model -a recording.wav` prints the transcript; `-a /dev/stdin` takes raw float32 samples from a pipe, so a microphone works through any recorder (on a Mac: `ffmpeg -f avfoundation -i ":0" -t 5 -ar 16000 -ac 1 -f f32le - | model -a /dev/stdin`). The kernel image (profile `qemu-virt-3g`) records from a virtio-sound input stream with `/listen [seconds]` or the `listen=S` boot argument, or transcribes samples the boot loader placed in RAM (`audio=ADDR,N`); `tests/image/hear.sh` checks that it gives the hosted build's embeddings and transcript bit for bit. 

## Voice agent

`ggufc convert chat.gguf --voice soprano.gguf --mmproj mmproj-soprano.gguf --hear Qwen3-ASR-0.6B-Q8_0.gguf --hear-mmproj mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` links three models into one program: the recognizer (in `hear/`, through `listen.h`), the chat model and the TTS model. In the chat demo `/listen [seconds]` records a spoken question (`$GGUFC_REC`, by default ffmpeg on macOS and arecord elsewhere) and `/hear <file>` takes a recording; the transcript becomes the question, and with `/voice` the answer is spoken. The kernel image does the same with `/listen` through virtio-sound in both directions. With Qwen2.5-0.5B it needs 2.16 GB of RAM (profile `qemu-virt-3g`), all of it static. `tests/image/agent.sh` boots it on recorded questions and checks what it heard, the answer and the spoken audio against the hosted build, sample for sample. On 32 test recordings (31 sentences spoken by the Soprano build and llama.cpp's sample recording) the transcripts are token for token those of llama.cpp, and the audio embeddings are not less accurate than llama.cpp's against a float64 reference (`tests/parity/asr_compare.py`).

## Real-time voice chat

`model -R` (hosted) and the `talk=1` boot argument (kernel image) run a spoken conversation: an energy-based voice activity detector on 20 ms frames finds the end of each question, the recognizer transcribes it as soon as the speaker pauses, the chat model's answer is cut into clauses and each clause is spoken while the next is generated. It is half duplex: the microphone is ignored while the answer plays.

- Hosted: `model -R` uses the Mac or Linux microphone and speaker (through ffmpeg or arecord/aplay); `model -R in.f32 out.f32` runs on files at real-time pace and prints one JSON line per turn. `--hear-cores N` gives the recognizer its own cores.
- Kernel image: `talk=1` reads the virtio-sound input stream, or `micfile=ADDR,N` (float32 16 kHz samples the boot loader placed in RAM, since QEMU has no virtual microphone input). [Video](https://youtu.be/tds7e9E7x6A).

| | first audio after the speaker stops, p50 / p99 / max |
|---|---|
| hosted, M5 Max, chat 4 cores + recognizer 4 cores | 620 / 1038 / 1140 ms |
| kernel image in QEMU, 1 core each | 1764 / 2038 / 2041 ms |

`tests/talk/conv.py` checks the detector's boundaries on a 31-sentence conversation; `tests/talk/check.py` (hosted) and `tests/talk/image_check.py` (image) check every transcript, answer and audio sample against the batch build.
