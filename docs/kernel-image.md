# The model as the kernel

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)



With a profile that has `platform = "image"` (see [`targets/qemu-virt.toml`](../targets/qemu-virt.toml)), the same output directory also builds an arm64 kernel image. QEMU's `-kernel` and U-Boot's `booti` load it like Linux. It sets up its own page tables, reads the device tree, answers on the serial console and can power off through PSCI. There is no OS, no libc and no allocator.

```sh
ggufc convert smollm2-135m-instruct-q8_0.gguf --target targets/qemu-virt.toml --ctx 2048 -o out/smol
ggufc image out/smol          # build/image/model.img; needs clang, ld.lld, llvm-objcopy
qemu-system-aarch64 -M virt -accel hvf -cpu host -m 1G -nographic \
  -kernel out/smol/build/image/model.img \
  -append "max_tokens=64 shutdown=1 prompt=What is the capital of France?"
```

```
ggufc image: 94891012 bytes model RAM, MMU on after 0.122 ms
The capital of France is Paris. It is a city that has been a beacon of culture, art, ...
{"platform": "image", "n_prompt": 37, "n_gen": 64, ..., "first_token_ms_since_entry": 54.7, ...}
```

Without `prompt=` the image is a chat console: questions are typed on the serial line and form one conversation, with the KV cache keeping the earlier turns. `/reset` starts a new conversation and `/off` powers off. `tests/image/chat.sh` checks a whole conversation against the hosted build, bit for bit for every turn (the hosted build has the same chat in a terminal: `model -i`):

```
> My name is Ada and I live in Turin.
Hello Ada! It's a pleasure to meet you. ...
> What is my name?
Your name is Ada.
> In which country is my city?
Your city is in Italy.
> /reset
[new conversation]
```

The console driver is PL011 or 16550 (`console = "ns16550@0x..."`), set by the profile.

## Booting with U-Boot

For image targets the converter also writes `boot.cmd` and `boot.scr`, a U-Boot script (no `mkimage` needed). Put `boot.scr` and `model.img` on a partition U-Boot scans and its distro boot loads the image with `booti` and starts it with U-Boot's own device tree. If `weights.bin` is next to them, the script loads it as the initrd for the image built by `make image-initrd`. Bootargs come from the U-Boot variable `ggufc_args`.

`ggufc sdcard -o card.img out/smol/boot.scr out/smol/build/image/model.img` writes these files into a disk image (MBR plus one FAT32 partition, deterministic, no host tools), ready for `dd` to an SD card or USB stick.

`tests/image/uboot.sh` runs this end to end: stock U-Boot 2025.01 for QEMU (Debian's `u-boot-qemu`) boots from a virtio disk. The answer is bit identical to the hosted build at 1 and 4 cores, with weights linked and as initrd.

## Multicore image

```sh
ggufc convert smollm2-135m-instruct-q8_0.gguf --target targets/qemu-virt.toml --ctx 2048 --cores 4 -o out/smol4
ggufc image out/smol4
qemu-system-aarch64 -M virt -accel hvf -cpu host -smp 4 -m 1G -nographic -kernel out/smol4/build/image/model.img -append "prompt=Hi"
```

Core 0 starts the other CPUs listed in the device tree with PSCI `CPU_ON`, or through the spin table when the device tree says so (the Raspberry Pi firmware has no PSCI). Each one turns on its MMU with core 0's page tables and waits for work. If there are fewer CPUs than the model was built for, the image halts with a message. A profile can choose the CPUs that compute by MPIDR, main one first: `cpus = ["0x400", "0x500", "0x600", "0x700"]`, the four Cortex-A76 of an RK3588. When the boot CPU is not on the list (U-Boot runs on an A55 there), the image starts the first listed CPU as the main core and parks the boot CPU. In QEMU `virt` with 8 CPUs and `cpus` 4 to 7, the output is bit identical to the hosted build at 1 and 4 cores. `make -C out/smol image-initrd` builds a 47 KB image without the weights: the boot loader passes `weights.bin` as the initrd, and the image checks its size and CRC-32 before reading any weight.

Measured on an Apple M5 Max with QEMU 11.1 + HVF, SmolLM2-135M Q8_0, ctx 2048, 128 tokens, median of 5 ([result file](../bench/results/20261203T200631Z-image-img-qemu.json)):

| | process start to first answer byte | decode tok/s |
|---|---|---|
| hosted process (macOS) | 53 ms | 300 |
| kernel image, weights linked | 127 ms (55 ms of it from the image's first instruction) | 293 |
| kernel image, weights as initrd | 117 ms (CRC-32 check of 138 MB included) | 298 |
| kernel image, RAM in 4 KiB pages instead of 2 MiB blocks | 128 ms | 265 |

The same at 4 cores (`--cores 4`, QEMU `-smp 4`, the hosted build with 4 threads; [result file](../bench/results/20261203T212352Z-image-img-mc4.json)):

| | process start to first answer byte | decode tok/s |
|---|---|---|
| hosted process (macOS, 4 threads) | 22 ms | 583 |
| kernel image, weights linked | 91 ms (20 ms of it from the image's first instruction; all 4 cores up 0.28 ms after entry) | 522 |
| kernel image, weights as initrd | 93 ms | 520 |
| kernel image, RAM in 4 KiB pages | 93 ms | 496 |

These are development numbers from a Mac, not from a target board.

**Against Linux + llama.cpp in the same VM.** The same QEMU VM (HVF, 4 vCPUs, 1 GB) boots either the GGUFC image or a Linux kernel whose initramfs runs a static llama.cpp b12952 on the same GGUF, with the same question already in the chat format (37 prompt tokens), 4 threads, greedy, logs off. Both give the same answer. Two Linux kernels: Debian trixie's arm64 installer kernel as shipped, and Linux 6.12 built for this VM (allnoconfig plus [`minimal.config`](../bench/linux/minimal.config), 4.6 MB, no modules). SmolLM2-135M Q4_K_M, median of 5, setup in [`bench/linux/`](../bench/linux/):

| QEMU launch to first answer byte | GGUFC image, same run | Linux + llama.cpp | Linux booted, init runs |
|---|---|---|---|
| Debian distro kernel ([result](../bench/results/20261204T110228Z-image-qv-smollm2-q4_k_m-c4.json)) | 94 ms | 333 ms | |
| Linux 6.12, minimal config ([result](../bench/results/20261204T110455Z-image-qv-smollm2-q4_k_m-c4.json)) | 87 ms | 238 ms | 117 ms |

With the minimal kernel, Linux takes about 117 ms from QEMU launch to running init, and llama.cpp then about 120 ms to load the model and answer. The image prints its banner 65 ms after launch (mostly QEMU creating the VM and loading the 100 MB file) and answers 23 ms after its first instruction. These are dev-host numbers in a VM, not a board result; power-on to first token on a real board is still to be measured.

The rest of the image's time to first answer is QEMU creating the VM and loading the file. The image's outputs are bit identical to the hosted build: same generated tokens and same logits at every step, on 16 questions × 128 tokens, with weights linked and as initrd, at 1 and 4 cores (`tests/image/compare.sh`, transcripts in `tests/image/results/`).

Every unknown architecture, tensor or quantization is a hard error. The compiler never guesses.

## Recordings

**With a voice.** The same kind of image with a chat model and a text-to-speech model compiled in, booted in QEMU with a virtio-sound card: the answer is printed, then spoken. **[Watch it with sound on YouTube (44 s)](https://youtu.be/oD9o6qEKD7Y)** (or [the MP4](demo-voice.mp4)); the GIF below is silent, click it for the video.

[![Terminal recording: Qwen2.5-0.5B and Soprano-80M compiled into one 802 MB arm64 kernel image, booted in QEMU with a virtio-sound device; the image answers a question and speaks the answer](demo-voice.gif)](https://youtu.be/oD9o6qEKD7Y)

*Qwen2.5-0.5B (Q4_K_M) answers and Soprano-1.1-80M speaks, both compiled into one kernel image: no Linux and no audio stack in the VM, the image drives the virtio-sound device itself. The sound in the MP4 is what QEMU recorded from that device ([`docs/demo-voice.tape`](demo-voice.tape), [`docs/make_voice_video.sh`](make_voice_video.sh)); `tests/image/voice.sh` checks it is bit identical to the hosted build's audio.*

**A voice agent.** Three models in one 1.7 GB kernel image: Qwen3-ASR-0.6B hears a spoken question, Qwen2.5-0.5B answers it, Soprano speaks the answer. **[Watch it with sound on YouTube (39 s)](https://youtu.be/cxrSwWr6oBE)** (or [the MP4](demo-agent.mp4)).

[![Terminal recording: a speech recognizer, a chat model and a TTS model compiled into one arm64 kernel image, booted in QEMU; the image hears a spoken question, prints it, answers and speaks the answer](demo-agent.gif)](https://youtu.be/cxrSwWr6oBE)

*QEMU cannot feed a sound file to a virtual microphone, so its loader puts the recorded question (spoken by the same TTS model) in the image's RAM (`audio=`); the video plays it while the command is typed. The image's answer is what QEMU recorded from its virtio-sound device ([`docs/demo-agent.tape`](demo-agent.tape), [`docs/make_agent_video.sh`](make_agent_video.sh)). `tests/image/agent.sh` checks what it heard, the answer and the spoken audio against the hosted build, bit for bit.*

![Terminal recording: the Qwen2.5-0.5B kernel image boots in QEMU straight into a chat; three questions answered on the serial console, then /off](demo-chat.gif)

*The same image without a baked prompt: it boots into a chat on the serial console. The KV cache keeps the turns, `/off` powers the VM off. [`docs/demo-chat.tape`](demo-chat.tape).*

![Terminal recording: SmolLM2-135M compiled for the Raspberry Pi 4 profile, booted in QEMU's raspi4b machine on 4 emulated cores, answering two questions on the mini UART](demo-pi4.gif)

*SmolLM2-135M (Q8_0) compiled for the Raspberry Pi 4 profile (`targets/raspi4.toml`) and booted in QEMU's emulated `raspi4b` machine (software emulation, no KVM) on 4 cores, chatting on the mini UART. The Pi 4 profile has not been run on real hardware yet. [`docs/demo-pi4.tape`](demo-pi4.tape).*
