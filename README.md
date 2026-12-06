# GGUFC

**Site, downloads and how-to: [antonellof.github.io/ggufc](https://antonellof.github.io/ggufc/)**

**A compiler for language models. It turns one GGUF model file into plain C99 code that runs that one model on one CPU: no inference engine, no operating system required, no memory allocation, and the exact RAM known before the program runs.**

**What it is for:** putting a small language model where an inference engine and an operating system are too much. Think of a device that boots straight into the model and answers on its serial port, a microcontroller that handles voice commands the moment power comes on, or a fleet of tiny virtual machines that each run one model without starting Linux. In all of these the model ships as one firmware-like artifact: the code is fixed, the memory is known in advance, and nothing gets parsed at startup.

![Terminal recording: Qwen2.5-0.5B Q4_K_M compiled to C, built into an arm64 kernel image, booted in QEMU on 4 cores and answering a question](docs/demo-qemu.gif)

*Qwen2.5-0.5B (Q4_K_M) compiled to C, built into a 382 MB arm64 kernel image and booted in QEMU with 4 cores: no Linux and no libc in the VM, the model answers on the serial console and powers the VM off. Recorded on a development Mac with [`docs/demo-qemu.tape`](docs/demo-qemu.tape) (VHS). It is a demo, not a speed measurement.*

**With a voice.** The same kind of image with a chat model and a text-to-speech model compiled in, booted in QEMU with a virtio-sound card: the answer is printed, then spoken. **[Watch it with sound on YouTube (44 s)](https://youtu.be/oD9o6qEKD7Y)** (or [the MP4](docs/demo-voice.mp4)); the GIF below is silent, click it for the video.

[![Terminal recording: Qwen2.5-0.5B and Soprano-80M compiled into one 802 MB arm64 kernel image, booted in QEMU with a virtio-sound device; the image answers a question and speaks the answer](docs/demo-voice.gif)](https://youtu.be/oD9o6qEKD7Y)

*Qwen2.5-0.5B (Q4_K_M) answers and Soprano-1.1-80M speaks, both compiled into one kernel image: no Linux and no audio stack in the VM, the image drives the virtio-sound device itself. The sound in the MP4 is what QEMU recorded from that device ([`docs/demo-voice.tape`](docs/demo-voice.tape), [`docs/make_voice_video.sh`](docs/make_voice_video.sh)); `tests/image/voice.sh` checks it is bit identical to the hosted build's audio.*

**A voice agent.** Three models in one 1.7 GB kernel image: Qwen3-ASR-0.6B hears a spoken question, Qwen2.5-0.5B answers it, Soprano speaks the answer. **[Watch it with sound on YouTube (39 s)](https://youtu.be/cxrSwWr6oBE)** (or [the MP4](docs/demo-agent.mp4)).

[![Terminal recording: a speech recognizer, a chat model and a TTS model compiled into one arm64 kernel image, booted in QEMU; the image hears a spoken question, prints it, answers and speaks the answer](docs/demo-agent.gif)](https://youtu.be/cxrSwWr6oBE)

*QEMU cannot feed a sound file to a virtual microphone, so its loader puts the recorded question (spoken by the same TTS model) in the image's RAM (`audio=`); the video plays it while the command is typed. The image's answer is what QEMU recorded from its virtio-sound device ([`docs/demo-agent.tape`](docs/demo-agent.tape), [`docs/make_agent_video.sh`](docs/make_agent_video.sh)). `tests/image/agent.sh` checks what it heard, the answer and the spoken audio against the hosted build, bit for bit.*

**It boots into a voice.** The same three models, now talking in real time: power on, and 13 ms after kernel entry the image is listening. It detects when you stop speaking, transcribes, streams the answer into the voice clause by clause, and listens again, with no Linux in the VM. **[Watch it with sound on YouTube (71 s)](https://youtu.be/tds7e9E7x6A)** (or [the MP4](docs/demo-talk.mp4)).

[![The serial console of an arm64 kernel image booting in QEMU, then a machine eye that listens and answers by voice](docs/demo-talk.gif)](https://youtu.be/tds7e9E7x6A)

*The console is the image's real serial output at the times it was printed. QEMU has no virtual microphone input, so the boot loader puts the recorded questions in RAM (`talk=1 micfile=ADDR,N`) and the image reads them at the pace of its timer, pausing while it answers. Replies start 1.4 to 2.0 s after the speaker stops, with the speech recognizer on one core (620 ms median on the Mac with 4 + 4 cores). `tests/talk/image_check.py` checks what it heard, every answer and every audio sample against the hosted build, bit for bit.*

**Seeing and deciding in real time.** A vision-language model, [Vision-Jev 0.8B](https://github.com/LMDHQ-0420/Vision-Jev) (Qwen3.5-0.8B with a vision tower and calibrated decision heads), compiled to C and driving a simulated car. The model answers six yes/no questions about each camera frame about twice a second; a reflex loop on its own core answers every 20 Hz sensor tick at once and never waits for the model. **[Watch it on YouTube (2 min)](https://youtu.be/2g4YEBnGS2Y)**: the build running as a kernel image in QEMU, with no OS in the VM.

[![Recording: a simulated car stops at a red light and drives on when it turns green; beside it the camera frame the model sees, its answers as bars, and the kernel image's serial console with each decision as it arrives](docs/demo-drive.gif)](https://youtu.be/2g4YEBnGS2Y)

*The kernel image in QEMU (6 model vCPUs + 1 reflex vCPU): the car slows for a red light within 40 m of the stop line, stops short of it, and drives on once the model sees green. Left: the simulator's 3D view and the 256×256 frame the model looks at, with its last answers. Right: the image's serial console, each line at the time it arrived. Decisions take p50 408 ms, max 480 ms in QEMU (348 ms / 408 ms hosted). See [Vision and real-time decisions](#vision-and-real-time-decisions).*

<details>
<summary>More recordings: a multi-turn chat on the image console, and the same thing on an emulated Raspberry Pi 4</summary>

![Terminal recording: the Qwen2.5-0.5B kernel image boots in QEMU straight into a chat; three questions answered on the serial console, then /off](docs/demo-chat.gif)

*The same image without a baked prompt: it boots into a chat on the serial console. The KV cache keeps the turns, `/off` powers the VM off. [`docs/demo-chat.tape`](docs/demo-chat.tape).*

![Terminal recording: SmolLM2-135M compiled for the Raspberry Pi 4 profile, booted in QEMU's raspi4b machine on 4 emulated cores, answering two questions on the mini UART](docs/demo-pi4.gif)

*SmolLM2-135M (Q8_0) compiled for the Raspberry Pi 4 profile (`targets/raspi4.toml`) and booted in QEMU's emulated `raspi4b` machine (software emulation, no KVM) on 4 cores, chatting on the mini UART. The Pi 4 profile has not been run on real hardware yet. [`docs/demo-pi4.tape`](docs/demo-pi4.tape).*

</details>

![GGUFC pipeline: a GGUF file and a target profile compile to a C99 project, which builds a hosted library, a freestanding library or a bootable arm64 kernel image](docs/pipeline.svg)

## The idea in one minute

To run a language model today, you install an inference engine such as llama.cpp. At startup the engine reads the model file, works out the shapes, builds a compute graph, allocates buffers and picks kernels. All of that is decided again on every start, on every machine, by a large general program that must handle any model.

GGUFC makes those decisions once, ahead of time, on your build machine. You give it a model (`model.gguf`) and a description of the target CPU (`targets/<cpu>.toml`). It writes a small C project in which:

- every tensor shape is a constant,
- every buffer has a fixed place in one static memory block, whose size the compiler prints,
- only the kernels this model needs are included, already chosen for this CPU,
- the tokenizer and chat template are generated tables,
- the weights stay binary and are linked in read-only memory (or passed in by the boot loader).

What comes out is about 40 KB of code plus the weights. Any C compiler builds it into a library, a command-line program, or an arm64 kernel image that boots in place of Linux.

## Why

- **Predictable.** No `malloc`, no file parsing, no graph to build. The RAM the model uses is `sizeof` one struct, printed at compile time and checked by the C compiler. This matters for embedded and safety-minded systems, where "it usually fits" is not good enough.
- **Small and auditable.** The generated code is short, readable C with fixed loops. You can review it, measure it and certify it. There is no interpreter between you and the arithmetic.
- **Runs where an engine cannot.** The same output builds with no libc and no libm (GGUFC ships the few functions it needs), so it runs on bare metal, in a boot loader, or inside a tiny virtual machine.
- **Fast from power-on.** A device that only has to answer questions does not need to boot a general-purpose OS first.

## Where it fits

| Use case | What GGUFC brings | Status |
|---|---|---|
| **Appliances that boot into the model** (kiosk, industrial panel, robot, offline assistant on an Arm board) | U-Boot loads the model as the kernel: no Linux to boot, no distribution to maintain, one image to update | Works in QEMU, booted directly and by stock U-Boot. RK3588 board run pending |
| **Instant-on, two chips** (voice or command front end) | A microcontroller answers the confident cases right after power-on and wakes the main processor only when unsure | Planned (Cortex-M33 + RK3588) |
| **Micro-VM "cells"** (one small VM per agent or tenant, under Firecracker, QEMU or Unikraft) | No guest OS to boot. The read-only weights can be shared, so each extra VM costs only its own working memory | Planned. The QEMU kernel image works today |
| **Air-gapped or security-sensitive systems** | No file parser, no network stack, no heap at runtime: a much smaller attack surface to audit | Holds for every build |
| **Certified or regulated products** | Static memory sized at compile time, fixed loops, the same output bit for bit from every build of a given model and target | Holds for every build |
| **Embedding in an existing C program** | One `.c` file and one header, about 40 KB of code, no dependencies | Works today (hosted library) |

On the development machine, the hosted build already starts and fits smaller than llama.cpp on the same model and prompt: first token in 136 ms against 258 ms, peak memory 119 MB against 293 MB, code 42 KB against 6.6 MB (SmolLM2-135M Q4_K_M, 4 threads; numbers in the result file below). Board numbers come once the board runs are done.

## What is new

Compiling a model to code has been done before for small networks (for example with ONNX or TVM), and LLMs have been run without an OS (UEFI applications, and a hand-written x86 kernel for one model). GGUFC combines three things that, as far as we know, had not been combined:

1. **It compiles from GGUF**, the format the local-LLM community already uses. GGUF has no graph, so GGUFC carries architecture templates (llama, qwen2) and turns the file's metadata into a fixed program.
2. **The model becomes the kernel.** The same GGUF compiles to an arm64 `Image` that QEMU or a stock U-Boot loads with `booti`, exactly like Linux, on boards without UEFI. The image sets up its own page tables, starts the other CPU cores, and answers on the serial console. Nothing else runs.
3. **It stays honest against llama.cpp.** Every build is checked position by position against a pinned llama.cpp: exactly (to 1e-3) for F32, and statistically for quantized models (below).

![Power on to first answer: Linux plus llama.cpp, against the GGUFC image booted directly by U-Boot](docs/boot-path.svg)

## Performance: measured results and limitations

Measured so far on the development machine (Apple M5 Max), with SmolLM2-135M in Q4_K_M, 4 threads, the same prompt for both engines ([result file](bench/results/20261204T063747Z-ggufc-smollm2-135m-instruct-q4_k_m-t4-prompt.json)):

![Benchmark: GGUFC against llama.cpp, SmolLM2-135M Q4_K_M, 4 threads](docs/bench-smollm2-q4_k_m-t4.svg)

| | llama.cpp b12952 | GGUFC | GGUFC ÷ llama.cpp |
|---|---|---|---|
| decode, tokens/s (higher is better) | 353 | 356 | 1.01× |
| prefill, tokens/s (higher is better) | 809 | 1105 | 1.37× |
| process start to first token (lower is better) | 258 ms | 136 ms | 0.52× |
| peak RAM (lower is better) | 293 MB | 119 MB | 0.41× |
| program code (lower is better) | 6,582 KB | 42 KB | 0.6% |

What this supports:

- **Same answers.** Every build passes the parity gates against llama.cpp (F32 within 1e-3; Q8_0 and Q4_K_M statistically, see below).
- **Less memory, far less code, faster start.** These follow from the design, not from tuning, and hold in every result file so far.
- **About the same speed per token.** Decode is limited by memory bandwidth, so we do not expect a large win, and we do not claim one. Per-token speed counts only when measured on the target board against llama.cpp with the same quantization and thread count.
- **Not yet shown:** anything on real target hardware. The kernel image is tested in QEMU (and through stock U-Boot in QEMU). Booting on an RK3588 board is the next step.

Figures are regenerated from result files with `python3 docs/make_figures.py bench/results/<file>.json`.

> **Status: early.** Llama-style models (SmolLM2, Qwen2.5, Llama 3.2) work end to end in F32, Q8_0 and Q4_K_M, as a hosted library and as a bootable arm64 kernel image in QEMU. Nothing here is production ready.

## What works today

| | |
|---|---|
| Architectures | `llama`, `qwen2` (llama-style decoder; Qwen2 q/k/v biases and NEOX RoPE), `qwen3` (the text decoder of Qwen3-ASR), `qwen35` (Qwen3.5's hybrid decoder: gated DeltaNet layers with recurrent state plus gated attention layers, interleaved M-RoPE for images) |
| Weight types | F32, Q8_0, and the Q4_K_M mix (Q4_K, Q5_0, Q6_K, Q8_0 in one file). The GGUF blocks are kept as they are ("exact" packing). When a tensor changes type between layers, the compiler emits one call per type, each guarded by a compile-time layer mask. |
| Targets | Hosted: `host-generic` (portable C), `host-neon` (Apple silicon), `aarch64-neon-dotprod` (Cortex-A76 class, e.g. RK3588). Kernel image: `qemu-virt`, `raspi4` (tested in QEMU's `raspi4b`), `rk3588` (not yet run on hardware). See [Run it on a target](#run-it-on-a-target). |
| Multicore | `cores = n` in the profile or `--cores n`: every matmul is split into fixed row ranges per core at compile time, with spin barriers between dependent kernels. Threads when hosted, PSCI `CPU_ON` in the kernel image. Tokens and logits are bit identical at 1, 2, 3 and 4 cores (`tests/multicore/check.sh`). |
| Tested models | SmolLM2-135M-Instruct, Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct; Qwen3-ASR-0.6B (speech in), Soprano-1.1-80M (speech out), Vision-Jev 0.8B (vision and decisions) |
| Encoders and heads | Soprano's Vocos decoder, Qwen3-ASR's audio encoder, Qwen3.5's (Qwen3-VL) vision tower, Vision-Jev's yes/no decision head. Each is fixed C with static state whose size the compiler prints, checked against a float64 reference and against llama.cpp |
| Tokenizer | Generated byte-level BPE with the `smollm`, `qwen2` and `llama-bpe` pre-tokenizers, and the model's chat template (ChatML, Llama 3). Identical token ids to llama.cpp on 2661 cases per model (scripts, emoji, numbers, contractions, whitespace, invalid UTF-8, fuzz), and identical chat prompts against the GGUF's own Jinja template. |
| Freestanding | `make FREESTANDING=1` builds the model library with no libc and no libm. GGUFC ships `memcpy`, `memset`, `memmove`, `strlen`, `expf`, `sqrtf`, `fabsf` and `nearbyintf` in portable C, and `make check-freestanding` fails if anything is left undefined. |
| F32 vs llama.cpp | Max logit difference on every position of 32 prompts, gate 1e-3: SmolLM2 6.9e-5 (NEON), 2.3e-4 (generic); Qwen2.5 2.5e-4 (NEON), 8.9e-4 (generic); Llama 3.2 1B 1.1e-4 (NEON), 2.6e-4 (generic). Llama's 4.9 GB of F32 weights are over the 4 GiB a linked section can hold, so that build maps weights.bin at run time. |
| Quantized vs llama.cpp | Q8_0 and Q4_K_M, all three models, generic and NEON, 32 prompts (4096 generated positions each): all twelve builds pass. See below. |

### How quantized builds are checked

llama.cpp does not agree with itself across its own valid kernel configurations. Its default (R: weight repacking on, flash attention off) and the configuration with both choices flipped (N: repacking off, flash attention on) pick different top tokens at 2 to 2.6% of positions, because of rounding alone. So a quantized build cannot be expected to match R exactly. Instead it must disagree with R no more than N does, position by position, teacher forced on the same tokens:

1. It must not change R's top token significantly more often than N does (one-sided exact McNemar test, p ≥ 0.05).
2. Its changes must not happen at larger top1-top2 margins than N's (one-sided Mann-Whitney test, p ≥ 0.05).
3. The mean KL divergence from R must be below 0.01.

These tests are calibrated against llama.cpp itself. Its third configuration (repacking off, flash attention off) goes through tests 1 and 2 as if it were a build. A test also passes when the build's p-value is at least llama.cpp's own, so the gate never asks for more than llama.cpp meets. This matters once: on Qwen2.5 Q4_K_M, llama.cpp's third configuration scores p 0.036 on test 1, exactly what our generic build scores.

```mermaid
flowchart LR
    ids["same token ids<br/>(teacher forced)"] --> R["llama.cpp R<br/>repack on, FA off"]
    ids --> N["llama.cpp N<br/>repack off, FA on"]
    ids --> B["GGUFC build"]
    R --> cmp{"per position:<br/>top-1 flips vs R"}
    N --> cmp
    B --> cmp
    cmp --> gate["McNemar p ≥ 0.05<br/>Mann-Whitney p ≥ 0.05<br/>KL < 0.01"]
```

| build | McNemar p | Mann-Whitney p | KL mean | top-1 vs R (llama.cpp N vs R) |
|---|---|---|---|---|
| SmolLM2-135M Q8_0 generic | 0.877 | 0.659 | 2.2e-03 | 0.9775 (0.9751) |
| SmolLM2-135M Q8_0 neon | 0.910 | 0.769 | 2.1e-03 | 0.9780 (0.9751) |
| SmolLM2-135M Q4_K_M generic | 0.762 | 0.763 | 4.1e-03 | 0.9753 (0.9739) |
| SmolLM2-135M Q4_K_M neon | 0.382 | 0.710 | 4.0e-03 | 0.9729 (0.9739) |
| Qwen2.5-0.5B Q8_0 generic | 0.307 | 0.143 | 3.1e-03 | 0.9817 (0.9829) |
| Qwen2.5-0.5B Q8_0 neon | 0.078 | 0.253 | 2.1e-03 | 0.9800 (0.9829) |
| Qwen2.5-0.5B Q4_K_M generic | 0.036 (llama.cpp's own: 0.036) | 0.449 | 3.5e-03 | 0.9785 (0.9829) |
| Qwen2.5-0.5B Q4_K_M neon | 0.078 | 0.276 | 3.8e-03 | 0.9795 (0.9829) |
| Llama-3.2-1B Q8_0 generic | 0.750 | 0.316 | 1.0e-03 | 0.9934 (0.9927) |
| Llama-3.2-1B Q8_0 neon | 0.500 | 0.477 | 1.6e-03 | 0.9924 (0.9927) |
| Llama-3.2-1B Q4_K_M generic | 0.280 | 0.952 | 3.5e-03 | 0.9858 (0.9871) |
| Llama-3.2-1B Q4_K_M neon | 0.908 | 0.968 | 4.4e-03 | 0.9890 (0.9871) |

Raw results are in [`tests/parity/results/`](tests/parity/results/) (`p32-*.json`).

## The model as the kernel

With a profile that has `platform = "image"` (see [`targets/qemu-virt.toml`](targets/qemu-virt.toml)), the same output directory also builds an arm64 kernel image. QEMU's `-kernel` and U-Boot's `booti` load it like Linux. It sets up its own page tables, reads the device tree, answers on the serial console and can power off through PSCI. There is no OS, no libc and no allocator.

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

### Booting with U-Boot

For image targets the converter also writes `boot.cmd` and `boot.scr`, a U-Boot script (no `mkimage` needed). Put `boot.scr` and `model.img` on a partition U-Boot scans and its distro boot loads the image with `booti` and starts it with U-Boot's own device tree. If `weights.bin` is next to them, the script loads it as the initrd for the image built by `make image-initrd`. Bootargs come from the U-Boot variable `ggufc_args`.

`ggufc sdcard -o card.img out/smol/boot.scr out/smol/build/image/model.img` writes these files into a disk image (MBR plus one FAT32 partition, deterministic, no host tools), ready for `dd` to an SD card or USB stick.

`tests/image/uboot.sh` runs this end to end: stock U-Boot 2025.01 for QEMU (Debian's `u-boot-qemu`) boots from a virtio disk. The answer is bit identical to the hosted build at 1 and 4 cores, with weights linked and as initrd.

### Multicore image

```sh
ggufc convert smollm2-135m-instruct-q8_0.gguf --target targets/qemu-virt.toml --ctx 2048 --cores 4 -o out/smol4
ggufc image out/smol4
qemu-system-aarch64 -M virt -accel hvf -cpu host -smp 4 -m 1G -nographic -kernel out/smol4/build/image/model.img -append "prompt=Hi"
```

Core 0 starts the other CPUs listed in the device tree with PSCI `CPU_ON`, or through the spin table when the device tree says so (the Raspberry Pi firmware has no PSCI). Each one turns on its MMU with core 0's page tables and waits for work. If there are fewer CPUs than the model was built for, the image halts with a message. A profile can choose the CPUs that compute by MPIDR, main one first: `cpus = ["0x400", "0x500", "0x600", "0x700"]`, the four Cortex-A76 of an RK3588. When the boot CPU is not on the list (U-Boot runs on an A55 there), the image starts the first listed CPU as the main core and parks the boot CPU. In QEMU `virt` with 8 CPUs and `cpus` 4 to 7, the output is bit identical to the hosted build at 1 and 4 cores. `make -C out/smol image-initrd` builds a 47 KB image without the weights: the boot loader passes `weights.bin` as the initrd, and the image checks its size and CRC-32 before reading any weight.

Measured on an Apple M5 Max with QEMU 11.1 + HVF, SmolLM2-135M Q8_0, ctx 2048, 128 tokens, median of 5 ([result file](bench/results/20261203T200631Z-image-img-qemu.json)):

| | process start to first answer byte | decode tok/s |
|---|---|---|
| hosted process (macOS) | 53 ms | 300 |
| kernel image, weights linked | 127 ms (55 ms of it from the image's first instruction) | 293 |
| kernel image, weights as initrd | 117 ms (CRC-32 check of 138 MB included) | 298 |
| kernel image, RAM in 4 KiB pages instead of 2 MiB blocks | 128 ms | 265 |

The same at 4 cores (`--cores 4`, QEMU `-smp 4`, the hosted build with 4 threads; [result file](bench/results/20261203T212352Z-image-img-mc4.json)):

| | process start to first answer byte | decode tok/s |
|---|---|---|
| hosted process (macOS, 4 threads) | 22 ms | 583 |
| kernel image, weights linked | 91 ms (20 ms of it from the image's first instruction; all 4 cores up 0.28 ms after entry) | 522 |
| kernel image, weights as initrd | 93 ms | 520 |
| kernel image, RAM in 4 KiB pages | 93 ms | 496 |

These are development numbers from a Mac, not from a target board.

**Against Linux + llama.cpp in the same VM.** The same QEMU VM (HVF, 4 vCPUs, 1 GB) boots either the GGUFC image or a Linux kernel whose initramfs runs a static llama.cpp b12952 on the same GGUF, with the same question already in the chat format (37 prompt tokens), 4 threads, greedy, logs off. Both give the same answer. Two Linux kernels: Debian trixie's arm64 installer kernel as shipped, and Linux 6.12 built for this VM (allnoconfig plus [`minimal.config`](bench/linux/minimal.config), 4.6 MB, no modules). SmolLM2-135M Q4_K_M, median of 5, setup in [`bench/linux/`](bench/linux/):

| QEMU launch to first answer byte | GGUFC image, same run | Linux + llama.cpp | Linux booted, init runs |
|---|---|---|---|
| Debian distro kernel ([result](bench/results/20261204T110228Z-image-qv-smollm2-q4_k_m-c4.json)) | 94 ms | 333 ms | |
| Linux 6.12, minimal config ([result](bench/results/20261204T110455Z-image-qv-smollm2-q4_k_m-c4.json)) | 87 ms | 238 ms | 117 ms |

With the minimal kernel, Linux takes about 117 ms from QEMU launch to running init, and llama.cpp then about 120 ms to load the model and answer. The image prints its banner 65 ms after launch (mostly QEMU creating the VM and loading the 100 MB file) and answers 23 ms after its first instruction. These are dev-host numbers in a VM, not a board result; power-on to first token on a real board is still to be measured.

The rest of the image's time to first answer is QEMU creating the VM and loading the file. The image's outputs are bit identical to the hosted build: same generated tokens and same logits at every step, on 16 questions × 128 tokens, with weights linked and as initrd, at 1 and 4 cores (`tests/image/compare.sh`, transcripts in `tests/image/results/`).

Every unknown architecture, tensor or quantization is a hard error. The compiler never guesses.

## Run it on a target

| Where | How | Status |
|---|---|---|
| Your machine (macOS, Linux; arm64 or x86) | `examples/smollm2/run.sh`, `examples/qwen2.5/run.sh`: a native program and C library | Works |
| QEMU, booted as the kernel | `examples/qemu/run.sh model.gguf "question" [cores]` | Works: HVF on Apple silicon, KVM on arm64 Linux, TCG anywhere else (slow) |
| QEMU through stock U-Boot | `tests/image/uboot.sh` (U-Boot loads `boot.scr`, then `booti`) | Works, bit identical to hosted |
| RK3588 / RK3588S boards (Radxa Rock 5, Orange Pi 5, Radxa CM5, Turing RK1) | [`examples/rk3588`](examples/rk3588): profile `targets/rk3588.toml`. U-Boot runs `boot.scr` and boots the model with `booti`; the console is the debug UART at 1500000 baud | Same boot path works in QEMU. Not yet run on hardware |
| Raspberry Pi 4 | [`examples/raspberry-pi`](examples/raspberry-pi): profile `targets/raspi4.toml`. The Pi firmware loads the model as its kernel; all 4 cores start through the firmware's spin table; the console is the mini UART on GPIO 14/15 | Works and is bit identical to hosted in QEMU's `raspi4b` (1 and 4 cores). Not yet run on a real Pi |
| Firecracker, Cloud Hypervisor, Unikraft (one microVM per model or agent) | Planned: a `microvm` platform, with the weights shared read-only across VMs | Not started |

Ready-made generated projects for SmolLM2 and Qwen2.5 on each of these targets are in [`examples/prebuilt`](examples/prebuilt). Their `weights.bin` files and the board images are downloads in the [release](https://github.com/antonellof/ggufc/releases/tag/v0.2.0). For those you need only a C compiler and `make`; no Rust and no GGUF.

QEMU in one command, with 4 cores and SmolLM2-135M Q4_K_M:

```sh
./examples/qemu/run.sh smollm2-135m-instruct-q4_k_m.gguf "What is the capital of France?" 4
```

```
ggufc image: 47708216 bytes model RAM, MMU on after 0.127 ms, 4 cores up after 0.276 ms
The capital of France is Paris.
{"platform": "image", "n_prompt": 37, "n_gen": 8, ..., "first_token_ms_since_entry": 21.991, ...}
```

That last line is a development run on a Mac under QEMU + HVF, not a board measurement.

## Example

Requirements: a stable Rust toolchain, a C compiler, `make`. Get [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) as a Q8_0 GGUF, either downloaded or converted with llama.cpp's `convert_hf_to_gguf.py` and `llama-quantize`. Then:

```sh
./examples/smollm2/run.sh path/to/smollm2-135m-instruct-q8_0.gguf
```

```
smollm2-135m-instruct-q8_0.gguf -> out/smollm2-example (host-neon, ctx 512, 30 layers)
  RAM     24112132 bytes (23.00 MiB), sizeof(m_ctx): KV cache 22.50 MiB + activations 0.50 MiB
  weights 144784448 bytes (138.08 MiB) in .rodata
  ...
The capital of France is Paris. It is a city that has been a beacon of culture, art, and innovation for centuries. ...
```

The RAM line is exact: it is `sizeof(m_ctx)`, the only memory the model uses, and the generated code does not compile if the two ever differ. `examples/qwen2.5/run.sh` does the same for Qwen2.5-0.5B-Instruct and takes a question:

```sh
./examples/qwen2.5/run.sh path/to/qwen2.5-0.5b-instruct-q8_0.gguf "Write a haiku about compilers."
```

Step by step:

```sh
cargo build --release
ggufc inspect model.gguf                       # metadata, tensors, tokenizer
ggufc convert model.gguf --target targets/host-neon.toml --ctx 2048 -o out/model
ggufc build out/model                          # make -C out/model
ggufc bench out/model --against model.gguf     # against llama.cpp, same prompt and threads
out/model/build/model -p "Why is the sky blue?"  # one chat turn, greedy, printed as text
out/model/build/model                          # chat in the terminal
```

### Chat in the terminal

Run the generated `model` with no arguments in a terminal and it opens a chat. The KV cache keeps the conversation. Answers stream as they are generated and Esc stops one. After each answer a status line gives the token count, decode speed, time to the first token and how much of the context is used. Keys: arrows to edit, Up and Down for history, Ctrl-A/E/U/W/L. Commands: `/reset`, `/stats`, `/help`, `/quit` (or Ctrl-D). It uses ANSI escapes and termios only, no library. Piped input gets the plain line mode (`model -i`).

```
qwen2.5-0.5b-instruct-q4_k_m.gguf
26.7 MB model RAM, context 1024 tokens, 1 core, greedy. /help for commands, Esc stops an answer, Ctrl-D quits.

> My name is Ada and I live in Turin.
Hello Ada! It's a pleasure to meet you. ...
47 tokens, 86.7 tok/s, first token 251 ms, context 89/1024

> What is my real name?
Your real name is Ada.
```

The kernel image gives the same chat on its serial console: the same prompt and status line, Esc to stop, and `/help`, `/stats`, `/reset`, `/off`.

To see every compiler decision, print the IR after any pass:

```sh
ggufc convert model.gguf --target targets/host-neon.toml --ctx 2048 --dump-ir plan_memory
```

Passes in order: `template`, `infer_shapes`, `fold_constants`, `tie_weights`, `plan_kv_cache`, `lower`, `plan_memory`, `plan_cores`, `tokenizer`, `plan_weights`.

## The generated library

```c
static m_ctx ctx;                          /* every buffer of the model, sizeof = M_RAM_BYTES */
int n = 0;
n += m_chat_prefix(M_ROLE_DEFAULT_SYSTEM, ids + n, M_CTX - n);  /* template's system turn */
n += m_chat_prefix(M_ROLE_USER, ids + n, M_CTX - n);
n += m_tokenize("Why is the sky blue?", ids + n, M_CTX - n);
n += m_chat_prefix(M_ROLE_END, ids + n, M_CTX - n);
n += m_chat_prefix(M_ROLE_ASSISTANT, ids + n, M_CTX - n);
m_init(&ctx);
m_eval(&ctx, ids, n, logits);              /* prefill, then one call per decode step */
int32_t next = m_sample(logits, &cfg, &rng);
m_detokenize(next, text, sizeof text);     /* the token's bytes */
```

Every function returns a negative error code instead of a count when a buffer is too small (checks left out above). Generation stops at `M_TOK_EOS` or `M_TOK_EOT`.

`m_hidden(&ctx, h)` writes the final normalized hidden state of the last evaluated position (`M_DIM` floats, the input of the output matmul) into `h`. Speech models such as Soprano feed it to their audio decoder. `m_eval` may be called with `logits` NULL when only the hidden state is needed.

**Speech output.** `ggufc convert soprano.gguf --mmproj mmproj-soprano.gguf` also compiles Soprano's audio decoder (Vocos: ConvNeXt blocks and an inverse STFT) into the same project. `m_voice_push` takes one hidden state per generated token and returns 32 kHz PCM as soon as a chunk is ready (`--voice-chunk`, 8 frames by default); `m_voice_end` flushes the rest. Streaming gives bit for bit the same audio as decoding the whole utterance at once, and its state is one static `m_voice` whose size the compiler prints. On the 8 test utterances its accuracy against a float64 reference is not worse than llama.cpp's. `ggufc convert chat.gguf --voice soprano.gguf --mmproj mmproj-soprano.gguf` puts a chat model and the TTS model in one program: the chat demo speaks with `/say <text>` and `/voice` (every answer), and the kernel image plays through a virtio-sound device (`voice=1` boot argument). `model -s "text" out.wav` writes speech to a file.

**Speech input.** `ggufc convert Qwen3-ASR-0.6B-Q8_0.gguf --mmproj mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` compiles a speech recognizer: the Qwen3 text decoder and its audio encoder (log-mel front end, three convolutions, an 18-layer transformer, the projector) in one project. `m_hear_encode` turns up to 30 s of 16 kHz PCM (`--hear-max-s`) into rows that `m_eval_embd` feeds to the decoder in place of token embeddings; the encoder state is one static `m_hear` whose size the compiler prints. `model -a recording.wav` prints the transcript; `-a /dev/stdin` takes raw float32 samples from a pipe, so a microphone works through any recorder (on a Mac: `ffmpeg -f avfoundation -i ":0" -t 5 -ar 16000 -ac 1 -f f32le - | model -a /dev/stdin`). The kernel image (profile `qemu-virt-3g`) records from a virtio-sound input stream with `/listen [seconds]` or the `listen=S` boot argument, or transcribes samples the boot loader placed in RAM (`audio=ADDR,N`); `tests/image/hear.sh` checks that it gives the hosted build's embeddings and transcript bit for bit. 

**Voice agent.** `ggufc convert chat.gguf --voice soprano.gguf --mmproj mmproj-soprano.gguf --hear Qwen3-ASR-0.6B-Q8_0.gguf --hear-mmproj mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` links three models into one program: the recognizer (in `hear/`, through `listen.h`), the chat model and the TTS model. In the chat demo `/listen [seconds]` records a spoken question (`$GGUFC_REC`, by default ffmpeg on macOS and arecord elsewhere) and `/hear <file>` takes a recording; the transcript becomes the question, and with `/voice` the answer is spoken. The kernel image does the same with `/listen` through virtio-sound in both directions. With Qwen2.5-0.5B it needs 2.16 GB of RAM (profile `qemu-virt-3g`), all of it static. `tests/image/agent.sh` boots it on recorded questions and checks what it heard, the answer and the spoken audio against the hosted build, sample for sample.On 32 test recordings (31 sentences spoken by the Soprano build and llama.cpp's sample recording) the transcripts are token for token those of llama.cpp, and the audio embeddings are not less accurate than llama.cpp's against a float64 reference (`tests/parity/asr_compare.py`).

**Vision.** `ggufc convert model.gguf --mmproj mmproj.gguf [--image-size 256x256]` compiles a Qwen3.5 vision-language model with its vision tower (a 12-block ViT and the patch merger). The frame size is fixed at compile time (512×512 by default: 256 image tokens; 256×256: 64). `m_see_encode` turns one RGB8 frame into image rows and `m_eval_image` evaluates them at their M-RoPE positions; the tower's state is one static `m_see`. Against a float64 reference its embeddings are 90-100 dB SNR (F32), where llama.cpp gives 46-51 dB; with llama.cpp's Q8_0 projector the two are equally close (`tests/parity/vjev_vis_compare.py`).

See [Vision and real-time decisions](#vision-and-real-time-decisions) for the decision heads and the two-loop runtime.

A multicore build (`M_CORES` > 1) needs its workers first. Run `m_worker(&ctx, i)` on a thread or CPU for each `i` from 1 to `M_CORES - 1` before calling `m_eval`. These calls never return, and the context must start zeroed (a static one does). `m_eval` runs on core 0 and shares every matmul with them. The demo `main.c` does this with pthreads.

Rules the generated code keeps:

- No `malloc`, no variable length arrays, no recursion, no file I/O outside the demo `main.c`.
- Every dimension is a compile-time constant.
- Weights are `const` and live in `.rodata`.
- The code compiles clean with `-std=c99 -Wall -Wextra -Wpedantic -Werror` on gcc and clang.
- Output is deterministic: the same GGUF, target and compiler version give byte-identical files. Constants such as the RoPE tables are computed with the compiler's own math, not the host libm.

## Vision and real-time decisions

[Vision-Jev](https://github.com/LMDHQ-0420/Vision-Jev) adds calibrated decision heads to Qwen3.5-0.8B: given a camera frame and a question, its *noul* head gives a probability for "yes" instead of generated text. GGUFC compiles the backbone, the vision tower and that head into one C program and adds a small runtime for acting on the answers in real time.

**Building it.** The weights come from Hugging Face ([LMDHQ-0420/vision-jev](https://huggingface.co/LMDHQ-0420/vision-jev), on top of `Qwen/Qwen3.5-0.8B`):

```sh
python tests/parity/vjev_merge.py Qwen3.5-0.8B vision-jev-0.8b vjev-merged    # LoRA merged into the base, F32
python convert_hf_to_gguf.py vjev-merged --outtype f32 --outfile vjev-0.8b-f32.gguf
llama-quantize vjev-0.8b-f32.gguf vjev-0.8b-q8_0.gguf Q8_0
python convert_hf_to_gguf.py vjev-merged --mmproj --outtype q8_0 --outfile mmproj-vjev-0.8b-q8_0.gguf
python tools/vjev_heads.py vision-jev-0.8b vjev-heads-0.8b.gguf               # the decision head as a small GGUF
ggufc convert vjev-0.8b-q8_0.gguf --mmproj mmproj-vjev-0.8b-q8_0.gguf --decide vjev-heads-0.8b.gguf \
    --image-size 256x256 --target targets/host-neon.toml --cores 6 --ctx 512 -o out/vjev
```

(`convert_hf_to_gguf.py` and `llama-quantize` are llama.cpp's; `vjev_heads.py` needs its `gguf-py`.) The program's RAM is 81 MiB at 256×256 and 109 MiB at 512×512 (context 512), all static.

**One frame, many questions.** `m_decide_frame(&ctx, &see, rgb)` runs the vision tower and evaluates the system turn and the image once; the system turn is evaluated only after `m_init` and restored for every later frame. `m_decide_noul(&ctx, state, question, &p)` restores the state after the image and evaluates only the question, so every further question costs a few dozen tokens. The decoder's recurrent DeltaNet state is snapshotted, and the KV cache needs no copy because entries past the snapshot are never read.

**Two loops.** One model decision is too slow for control, so the runtime has two loops:

- the *decider* runs on the model's cores: it takes the latest posted frame and answers every question about it, one decision in flight at a time;
- the *reflex loop* runs on its own core at a fixed rate, posts frames and reads the latest answers. It never waits for the model. Without a decision for too long it falls back to a safe default.

`m_tick_post`, `m_tick_step` and `m_tick_read` are the mailbox between them (two counters and double-buffered answers, no locks). Hosted, the reflex loop is a thread; in the kernel image it is one more CPU, started with PSCI like the model's cores.

```c
static m_ctx ctx; static m_see see; static m_tick box;   /* all static, sizes printed by ggufc */

/* direct use: one frame, then any number of questions */
m_decide_frame(&ctx, &see, rgb);                          /* M_SEE_W x M_SEE_H RGB8 */
m_decide_noul(&ctx, NULL, "Is the traffic light red?", &p_red);

/* two loops: the decider on the model's core 0 (cores 1.. run m_worker) ... */
for (;;) m_tick_step(&ctx, &see, &box);                   /* 1 when it answered a frame */
/* ... and the reflex loop on another core, every tick */
box.nq = 2; box.q[0] = "Is the traffic light red?"; box.q[1] = "Is there a person standing on the road ahead?";
if (want_frame) m_tick_post(&box, camera_rgb, tick);     /* 0 while a decision is in flight */
if (m_tick_read(&box, p, &frame_tick, &err) > seen) { /* new answers p[0..nq-1] */ }
```

**The driving demo.** [`tests/drive`](tests/drive) is a deterministic driving simulator with its own small 3D renderer (flat-shaded polygons, no assets). The scene has a winding road, a red light that turns green after the car has waited at it, a person who steps off the road after the car stops, a parked car that drives off, and a second, green light. The car side is [`runtime/decide/drive.c`](runtime/decide/drive.c), copied into every decision build:

- the decider asks six questions per frame: car ahead, person on the road, light red, light green, curve left, curve right;
- the reflex loop answers every 20 Hz sensor tick with GO, SLOW or STOP from a C rule table with hysteresis per question. It stops for a person or a car ahead and slows for curves. For a red light that beats green, it slows within 40 m of the map's next stop line and stops within 11 m;
- steering is lane keeping on a lane sensor. The stop line distance comes from the map: the model judges what the light shows, not where to stop.

They talk over one line protocol, so the same simulator drives the hosted program (`model -J frame.rgb`, over stdin and stdout) and the kernel image (boot argument `drive=0xf0000000`, over the serial console). Frames go through shared memory, as a camera writes into a buffer: QEMU's guest RAM is a file the simulator maps.

```sh
ggufc convert vjev-0.8b-q8_0.gguf --mmproj mmproj-vjev-0.8b-q8_0.gguf --decide vjev-heads-0.8b.gguf \
    --image-size 256x256 --target targets/qemu-virt-3g.toml --cores 6 --ctx 512 -o out/drive
tests/drive/drive.sh out/drive          # recorded drive (image vs hosted), then real time drives
docs/make_drive_video.sh out/drive      # the video from the real time drives
python tests/drive/sim.py --hosted out/drive/build/model --out out/run    # one drive by hand
```

Measured on an Apple M5 Max (Q8_0 model and tower, 6 model cores, 256×256 frames, 6 questions per frame; raw results in [`tests/drive/results/`](tests/drive/results/)):

| | hosted (macOS) | kernel image (QEMU + HVF) |
|---|---|---|
| model decision: frame + 6 questions, p50 / p99 / max | 348 / 372 / 408 ms | 408 / 423 / 480 ms |
| reflex reply to a sensor tick, p50 / p99 / max | 1 / 11 / 24 µs | 1 / 471 / 553 µs (each console byte traps to QEMU) |
| replies that missed their 50 ms tick | 0 of 2303 | 0 of 2260 |
| the drive | 115 s, no collision, every stop and restart | 113 s, the same |
| launch to ready | | 0.28 s |

The cost of one decision by frame size, hosted (steady state; the first frame pays the weights' page-in):

| frame | image tokens | vision tower + image | each question | frame + 6 questions |
|---|---|---|---|---|
| 512×512 | 256 | 729 ms | 41 ms | 0.98 s |
| 384×384 | 144 | 328 ms | 40 ms | 0.57 s |
| 256×256 | 64 | 120 ms | 38 ms | 0.35 s |

The work is split across cores the same way at any core count, so answers are bit identical at 1 and 6 cores.

**Checks.**

- **Recorded drive:** in lockstep (virtual time, a decision applied a fixed number of ticks after its frame), the kernel image and the hosted freestanding build drive the whole course bit identically: 2154 ticks, 239 decisions, every answer's float bits, every reply, frame and car state (`tests/drive/compare.py`).
- **Backbone:** Vision-Jev's decoder passes the same gates as the other models on 32 prompts. F32 within 1e-3 of llama.cpp (1.3e-4 NEON); Q8_0 through the McNemar / Mann-Whitney / KL gate (p 0.50 / 0.63, KL 1.2e-3).
- **Decisions:** in F32, the prompt ids equal Hugging Face's processor on 64 questions, and the answers equal a float64 run of the original PyTorch model (KL below 1e-8, every decision the same). In Q8_0, GGUFC flips no decision of the float64 run and llama.cpp with the same files flips one; KL 2.2e-3 against llama.cpp's 2.1e-3 (`tests/parity/vjev_decide_compare.py`).

**Limits.**

- **Accuracy:** the model is right on about 70% of yes/no questions about simple synthetic scenes, at every frame size we tried (`tests/parity/vjev_scenes.py`, `vjev_size_compare.py`). In the drive it sees red lights (0.98-0.99), green lights (0.99) and nearby cars (0.78-0.86) well. It sometimes reads a distant parked car as a person and red tail lights as a red light; the video shows both.
- **Frame size:** 256×256 is the only size that fits a 500 ms decision. Its answers differ from 512×512 on 17% of the scene questions; where they differ, 256×256 matches the ground truth 29 times and 512×512 20 times.
- **Hardware:** this is a simulator on a development Mac. Board latency, a real camera and real sensors are still to do.

## Roadmap

1. **Generator**: llama and qwen2, F32/Q8_0, generated tokenizer and chat template, hosted on the Mac and aarch64, freestanding library.
2. **The model is the kernel**: the same GGUF compiles to an arm64 kernel `Image` that QEMU or stock U-Boot boots in place of Linux. Works in QEMU, directly and through U-Boot.
3. **Bare metal on RK3588** (prepared without the board: 16550 console, profile, U-Boot script, multicore through PSCI): power-on to first token, measured against Linux with llama.cpp.
4. **Vision and decisions** (works in simulation): Vision-Jev 0.8B with the two-loop runtime, hosted and as a kernel image in QEMU; next on RK3588 with a camera.
5. **Q4_K_M** (works, gates pass) and 1B-class models: Llama 3.2 1B passes every gate (Llama 3 RoPE factors, `llama-bpe` tokenizer and chat template identical to llama.cpp). Then faster K-quant kernels.
6. **Ready-made builds** (done for SmolLM2 and Qwen2.5): generated sources in [`examples/prebuilt`](examples/prebuilt), with `weights.bin` and board images as release downloads.
7. **Instant-on**: a tiny model on a microcontroller answers while the SoC boots the large one.
8. **Cells**: the same image as a microVM (Firecracker, Unikraft), many small agents sharing read-only weights.

Speed per token is not claimed. Decode is bound by memory bandwidth, and any speed number will come with a result file in `bench/results/` from the same board, quantization and thread count as llama.cpp.

## Repository

```
crates/ggufc-gguf     GGUF v3 reader
crates/ggufc-arch     architecture templates: GGUF metadata and tensor names -> Model IR
crates/ggufc-ir       Model IR, Kernel IR, passes, memory planner
crates/ggufc-pack     weight packing into kernel layouts
crates/ggufc-emit-c   C99 emitter
crates/ggufc-cli      the ggufc command
runtime/              C kernels (generic, NEON) with tests, tokenizer, fixed API, demo driver,
                      platform layer (freestanding set, arm64 kernel image)
targets/              one profile per CPU
tests/parity/         logits comparison against a pinned llama.cpp, and the speech and vision references
tests/image/          kernel image against the hosted build, bit for bit (chat, voice, U-Boot, multicore)
tests/drive/          driving simulator, recorded drive gate, real time drives, demo video
tools/                vjev_heads.py: Vision-Jev's decision head as a GGUF
bench/                benchmark scripts and raw results
docs/                 README figures and the script that draws them from result files
spike/                the hand-written C the generator was checked against (frozen)
```

Tests:

```sh
cargo test --workspace                     # model tests are skipped without the GGUF
make -C runtime/kernels test               # SIMD kernels against the generic C kernels
make -C runtime/platform test              # the freestanding set against libm (sqrtf bit exact)
ggufc verify out/model --tag q4_k_m        # logits against llama.cpp (needs the reference set)
QUANTS="q8_0 q4_k_m" tests/parity/ref32.sh # build the reference set (R and N) with the pinned llama.cpp
python tests/parity/tok_compare.py out/model model.gguf   # token ids against llama.cpp
tests/drive/drive.sh out/drive             # decision builds: recorded drive, image vs hosted, and real time drives
```

## License

Apache-2.0, see [LICENSE](LICENSE).
