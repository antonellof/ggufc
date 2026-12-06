# Correctness

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)

Every build is checked against a pinned llama.cpp, position by position: exactly for F32, statistically for quantized weights. Every unknown architecture, tensor or quantization is a hard error; the compiler never guesses.

## F32

Max logit difference on every position of 32 prompts, gate 1e-3: SmolLM2 6.9e-5 (NEON), 2.3e-4 (generic); Qwen2.5 2.5e-4 (NEON), 8.9e-4 (generic); Llama 3.2 1B 1.1e-4 (NEON), 2.6e-4 (generic). Llama's 4.9 GB of F32 weights are over the 4 GiB a linked section can hold, so that build maps weights.bin at run time.

## Quantized builds

llama.cpp does not agree with itself across its own valid kernel configurations. Its default (R: weight repacking on, flash attention off) and the configuration with both choices flipped (N: repacking off, flash attention on) pick different top tokens at 0.7 to 2.6% of generated positions, because of rounding alone. So a quantized build cannot be expected to match R exactly. Instead it must disagree with R no more than N does, position by position, teacher forced on the same tokens:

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

Raw results are in [`tests/parity/results/`](../tests/parity/results/) (`p32-*.json`).

## Tokenizer

Identical token ids to llama.cpp on 2661 cases per model (scripts, emoji, numbers, contractions, whitespace, invalid UTF-8, fuzz), and identical chat prompts against the GGUF's own Jinja template (`tests/parity/tok_compare.py`).

## Kernel image and multicore

The kernel image gives the hosted build's tokens and logits bit for bit (`tests/image/compare.sh`, `chat.sh`, `uboot.sh`), and so does every core count (`tests/multicore/check.sh`). Speech and vision builds have their own checks, listed in [Speech](speech.md) and [Vision](vision.md).
