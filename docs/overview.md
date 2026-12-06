# Overview

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)

![GGUFC pipeline: a GGUF file and a target profile compile to a C99 project, which builds a hosted library, a freestanding library or a bootable arm64 kernel image](pipeline.svg)

## The idea

To run a language model today, you install an inference engine such as llama.cpp. At startup the engine reads the model file, works out the shapes, builds a compute graph, allocates buffers and picks kernels. All of that is decided again on every start, on every machine, by a large general program that must handle any model.

GGUFC makes those decisions once, ahead of time, on your build machine. You give it a model (`model.gguf`) and a description of the target CPU (`targets/<cpu>.toml`). It writes a small C project in which:

- every tensor shape is a constant,
- every buffer has a fixed place in one static memory block, whose size the compiler prints,
- only the kernels this model needs are included, already chosen for this CPU,
- the tokenizer and chat template are generated tables,
- the weights stay binary and are linked in read-only memory (or passed in by the boot loader).

What comes out is about 40 KB of code plus the weights. Any C compiler builds it into a library, a command-line program, or an arm64 kernel image that boots in place of Linux.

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

![Power on to first answer: Linux plus llama.cpp, against the GGUFC image booted directly by U-Boot](boot-path.svg)
