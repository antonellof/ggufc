# Performance

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)

Results come from raw JSON files in [`bench/results/`](../bench/results/). A speed claim is made only with a result file from the same machine, quantization, thread count and prompt for both engines.

## Against llama.cpp, hosted

Measured so far on the development machine (Apple M5 Max), with SmolLM2-135M in Q4_K_M, 4 threads, the same prompt for both engines ([result file](../bench/results/20261204T063747Z-ggufc-smollm2-135m-instruct-q4_k_m-t4-prompt.json)):

![Benchmark: GGUFC against llama.cpp, SmolLM2-135M Q4_K_M, 4 threads](bench-smollm2-q4_k_m-t4.svg)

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

## Kernel image timings

Start-up and decode of the kernel image in QEMU, and the image against Linux + llama.cpp booted in the same VM, are in [The model as the kernel](kernel-image.md#multicore-image). Speech and vision latencies are in [Speech](speech.md) and [Vision](vision.md).
