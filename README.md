# GGUFC

[![CI](https://github.com/antonellof/ggufc/actions/workflows/ci.yml/badge.svg)](https://github.com/antonellof/ggufc/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**A compiler for language models: one GGUF file in, plain C99 out, no inference engine and no operating system needed.**

![Terminal recording: Qwen2.5-0.5B Q4_K_M compiled to C, built into an arm64 kernel image, booted in QEMU on 4 cores and answering a question](docs/demo-qemu.gif)

*Qwen2.5-0.5B compiled to C, built into a 382 MB arm64 kernel image and booted in QEMU on 4 cores. No Linux and no libc in the VM: the model answers on the serial console and powers off.*

## Index

1. [What is GGUFC](#what-is-ggufc)
2. [Why](#why)
3. [Applications](#applications)
4. [Demos](#demos)
5. [Quick start](#quick-start)
6. [What works today](#what-works-today)
7. [Performance](#performance)
8. [Documentation](#documentation)
9. [Roadmap](#roadmap)
10. [Contributing](#contributing)
11. [License](#license)

## What is GGUFC

GGUFC is an ahead-of-time compiler. You give it a model in the GGUF format (the format llama.cpp and the local-LLM community use) and a profile of the target CPU. It writes a small, self-contained C project that runs that one model on that one CPU.

In the generated project:

- every tensor shape is a constant;
- every buffer has a fixed place in one static memory block, and the compiler prints its size;
- only the kernels this model needs are included, chosen for the target CPU;
- the tokenizer and chat template are generated tables;
- the weights stay binary, linked read-only or passed in by the boot loader.

Any C compiler builds it into a C library, a command-line program, or an arm64 kernel image that boots in place of Linux. About 40 KB of code, plus the weights.

## Why

An inference engine such as llama.cpp reads the model file at every start, works out shapes, builds a graph, allocates buffers and picks kernels, every time and on every machine. GGUFC makes those decisions once, on your build machine. That gives you:

- **Predictable memory.** No `malloc`, no file parsing, no graph. The model's RAM is `sizeof` one struct, known before the program runs and checked by the C compiler.
- **Small and auditable code.** Short, readable C with fixed loops. You can review it, measure it and certify it.
- **No operating system needed.** The code builds with no libc and no libm, so it runs on bare metal, in a boot loader or in a tiny virtual machine.
- **Fast from power-on.** A device that only answers questions does not have to boot a general-purpose OS first.
- **Checked results.** Every build is compared with a pinned llama.cpp, position by position ([Correctness](docs/correctness.md)).

It is not a general inference engine: it supports a short list of models, and does them exactly.

## Applications

| Application | What GGUFC brings | Status |
|---|---|---|
| **Devices that boot into the model** (kiosk, industrial panel, robot, offline assistant on an Arm board) | The boot loader starts the model as the kernel: no Linux to boot or maintain, one image to update | Works in QEMU, directly and through stock U-Boot; board run pending ([video](https://youtu.be/tds7e9E7x6A)) |
| **Voice and vision on the device** (voice assistant, camera that decides) | Speech recognition, chat, speech output and vision models compiled into one program with static memory | Works hosted and as a kernel image in QEMU: voice chat ([video](https://youtu.be/tds7e9E7x6A)), voice agent ([video](https://youtu.be/cxrSwWr6oBE)), driving ([video](https://youtu.be/2g4YEBnGS2Y)) |
| **Robots with several models** | One model per task (hearing, thinking, seeing, moving), each its own image, sharing one memory | Works in simulation: ears, brain and legs as three QEMU images drive a MuJoCo robot dog by voice ([video](https://youtu.be/Me2sC8PvpGU)) |
| **Air-gapped or security-sensitive systems** | No file parser, no network stack, no heap at run time: a small attack surface to audit | Holds for every build |
| **Certified or regulated products** | Memory sized at compile time, fixed loops, byte-identical output for the same model and target | Holds for every build |
| **Embedding in a C program** | One `.c` file and one header, no dependencies | Works today |
| **Instant-on, two chips** | A microcontroller answers simple requests at power-on and wakes the main chip only when needed | Planned |
| **One microVM per agent** (Firecracker, Unikraft) | No guest OS to boot; read-only weights shared between VMs | Planned |

More on the design and how it compares with other approaches: [Overview](docs/overview.md).

## Demos

Each demo runs on a development Mac, as a kernel image in QEMU with no OS in the VM. The sound is what QEMU recorded from the image's own virtio-sound driver, and each run is checked bit for bit against the hosted build.

| | What it shows | Video |
|---|---|---|
| **A robot dog with three brains** | Three kernel images in three VMs share one memory: the ears hear a command, the brain (Llama 3.2 1B) decides in 0.8 to 0.9 s, the legs (28 KB, no model) walk a simulated Go2 | [YouTube, 2 min](https://youtu.be/Me2sC8PvpGU) |
| **It boots into a voice** | Speech recognizer, chat model and voice in one image: listening 13 ms after kernel entry, then a spoken conversation in real time | [YouTube, 71 s](https://youtu.be/tds7e9E7x6A) |
| **Voice agent** | Qwen3-ASR hears a spoken question, Qwen2.5 answers, Soprano speaks | [YouTube, 39 s](https://youtu.be/cxrSwWr6oBE) |
| **With a voice** | A chat model and a text-to-speech model in one image | [YouTube, 44 s](https://youtu.be/oD9o6qEKD7Y) |
| **Seeing and deciding** | Vision-Jev 0.8B drives a simulated car: six yes/no questions per frame, a reflex loop on its own core | [YouTube, 2 min](https://youtu.be/2g4YEBnGS2Y) |

[![The serial console of an arm64 kernel image booting in QEMU, then a machine eye that listens and answers by voice](docs/demo-talk.gif)](https://youtu.be/tds7e9E7x6A)

More recordings (a chat on the image console, an emulated Raspberry Pi 4) and how each demo is made: [Kernel image](docs/kernel-image.md), [Speech](docs/speech.md), [Vision](docs/vision.md), [Robot](docs/robot.md).

## Quick start

You need a stable Rust toolchain, a C compiler and `make`, and a GGUF model, for example [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) in Q8_0.

```sh
cargo build --release
./examples/smollm2/run.sh path/to/smollm2-135m-instruct-q8_0.gguf
```

```
smollm2-135m-instruct-q8_0.gguf -> out/smollm2-example (host-neon, ctx 512, 30 layers)
  RAM     24112132 bytes (23.00 MiB), sizeof(m_ctx): KV cache 22.50 MiB + activations 0.50 MiB
  weights 144784448 bytes (138.08 MiB) in .rodata
The capital of France is Paris. ...
```

Step by step:

```sh
ggufc inspect model.gguf                                   # metadata, tensors, tokenizer
ggufc convert model.gguf --target targets/host-neon.toml --ctx 2048 -o out/model
ggufc build out/model                                      # make -C out/model
out/model/build/model                                      # chat in the terminal
ggufc verify out/model --tag q8_0                          # logits against llama.cpp
```

Boot it as a kernel in QEMU, 4 cores:

```sh
./examples/qemu/run.sh smollm2-135m-instruct-q4_k_m.gguf "What is the capital of France?" 4
```

No Rust? [`examples/prebuilt`](examples/prebuilt) has generated projects for SmolLM2 and Qwen2.5 on every target; the weights and board images are in the [release](https://github.com/antonellof/ggufc/releases/tag/v0.3.0).

> **Status: early.** Llama-style models work end to end as a hosted library and as a kernel image in QEMU. Nothing has run on real target hardware yet, and nothing here is production ready.

## What works today

| | |
|---|---|
| Architectures | `llama`, `qwen2`, `qwen3` (Qwen3-ASR's decoder), `qwen35` (Qwen3.5 hybrid DeltaNet + attention) |
| Weights | F32, Q8_0, Q4_K_M |
| Models tested | SmolLM2-135M, Qwen2.5-0.5B, Llama 3.2 1B; Qwen3-ASR-0.6B (speech in, [video](https://youtu.be/cxrSwWr6oBE)), Soprano-80M (speech out, [video](https://youtu.be/oD9o6qEKD7Y)), Vision-Jev 0.8B (vision, [video](https://youtu.be/2g4YEBnGS2Y)) |
| Hosted targets | portable C, Apple silicon (NEON), Cortex-A76 class with dotprod |
| Kernel image | QEMU `virt` (directly and through stock U-Boot, [video](https://youtu.be/tds7e9E7x6A)), Raspberry Pi 4 and RK3588 profiles (tested in QEMU, not yet on hardware) |
| Multicore | fixed work split per core, bit identical at any core count; threads hosted, PSCI in the image |
| Checked against llama.cpp | all F32, Q8_0 and Q4_K_M builds of the three chat models pass ([Correctness](docs/correctness.md)) |

## Performance

SmolLM2-135M Q4_K_M, 4 threads, same prompt, on an Apple M5 Max ([result file](bench/results/20261204T063747Z-ggufc-smollm2-135m-instruct-q4_k_m-t4-prompt.json)):

| | llama.cpp b12952 | GGUFC |
|---|---|---|
| decode, tokens/s | 353 | 356 |
| prefill, tokens/s | 809 | 1105 |
| process start to first token | 258 ms | 136 ms |
| peak RAM | 293 MB | 119 MB |
| program code | 6,582 KB | 42 KB |

Less memory, far less code and a faster start follow from the design. Per-token speed is about the same, because decoding is limited by memory bandwidth; we do not claim more. Board numbers will come with result files. Details: [Performance](docs/performance.md).

## Documentation

| Page | Contents |
|---|---|
| [Overview](docs/overview.md) | The idea, where it fits, what is new compared with other approaches |
| [The model as the kernel](docs/kernel-image.md) | The arm64 kernel image, booting with U-Boot, multicore, boot timings, against Linux + llama.cpp, more recordings |
| [Run it on a target](docs/targets.md) | Your machine, QEMU, RK3588, Raspberry Pi 4, prebuilt projects |
| [The generated library](docs/library.md) | The C API, multicore workers, the terminal chat, the IR dumps |
| [Speech](docs/speech.md) | Speech output, speech input, the voice agent, real-time voice chat |
| [Vision and real-time decisions](docs/vision.md) | The vision tower, decision heads, the two-loop runtime, the driving simulator |
| [A robot with several images](docs/robot.md) | Ears, brain and legs as three kernel images on one shared memory, the MuJoCo robot dog |
| [Correctness](docs/correctness.md) | How every build is checked against llama.cpp, with all results |
| [Performance](docs/performance.md) | Benchmarks and how they are measured |
| [Best practices](docs/best-practices.md) | Choosing weights, sizing memory, verifying builds, multicore, measuring, real-time design |
| [Development](docs/development.md) | Repository layout, tests, contributing |

## Roadmap

- **Done:** the compiler for llama-style models (F32, Q8_0, Q4_K_M); the kernel image in QEMU and through U-Boot; speech in, speech out and real-time voice chat; vision with decisions in simulation; a voice-commanded robot dog from three images sharing one memory (in simulation); prebuilt projects.
- **Next:** booting on an RK3588 board and measuring power-on to first token against Linux + llama.cpp; an eyes image for the robot, so it finds things with its camera instead of the simulator's positions.
- **Later:** a microcontroller that answers while the main chip boots; one microVM per agent, sharing read-only weights.

## Contributing

Issues and pull requests are welcome. Read [Development](docs/development.md) first: changes come in small steps with tests, generated C stays strict C99 with no allocation, and a tolerance is never loosened to make a test pass.

## License

Apache-2.0, see [LICENSE](LICENSE).
