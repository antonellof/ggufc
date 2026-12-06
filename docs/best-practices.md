# Best practices

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)

How to get a correct, small and predictable build, from choosing the model to measuring it on the target.

## Choosing the model and the weights

- **Start with F32, then quantize.** An F32 build must match llama.cpp within 1e-3 on every position (`ggufc verify out/model --tag f32`). Once it does, any difference in a Q8_0 or Q4_K_M build comes from the quantization, not from the model template.
- **Q8_0 for accuracy, Q4_K_M for size.** Both pass the same statistical gate against llama.cpp ([Correctness](correctness.md)). Q4_K_M weights are smaller; whether that also decodes faster on your board is something to measure, not assume.
- **Stay within the supported list.** Architectures `llama`, `qwen2`, `qwen3`, `qwen35`; weights F32, Q8_0, Q4_K_M. Anything else is a hard error with a message: the compiler does not guess, so there is no silent fallback to worry about.

## Sizing memory

- **Pick the context length on purpose.** The KV cache is most of the RAM: SmolLM2-135M needs 23 MB at `--ctx 512` and about 95 MB at `--ctx 2048`. Use the shortest context your conversations need.
- **Trust the RAM line.** `ggufc convert` prints `RAM ... bytes`: that is `sizeof(m_ctx)`, every byte the model uses, and the generated code does not compile if the two differ. Size the target from that number plus the weights; there is no heap to leave room for.
- **Linked weights or initrd.** Linked weights (`make image`) give one file to boot. Weights as an initrd (`make image-initrd`) give a 47 KB image and let you replace the weights without relinking; the image checks their size and CRC-32 first. Weights over 4 GiB cannot be linked into one section: map `weights.bin` at run time instead.

## Building and checking

- **Verify every build, not just the first.** `ggufc verify` for logits, `tests/parity/tok_compare.py` for token ids. A new target, a new core count or a new quantization is a new build.
- **Check bare-metal builds for leftovers.** `make check-freestanding` fails if the library still needs anything from libc or libm. Run it before porting to a new board.
- **Look at the decisions.** `--dump-ir <pass>` prints the IR after any pass (`plan_memory` for buffer offsets, `plan_cores` for the work split). When a build surprises you, read the dump before the C.
- **Keep generated projects.** Output is deterministic: the same GGUF, target profile and converter version give byte-identical files. Commit the generated project or its checksums, and a diff tells you exactly what a converter upgrade changed.

## Multicore

- **Use the fast cores only.** On big.LITTLE chips list the big cores in the profile (`cpus = ["0x400", "0x500", "0x600", "0x700"]` for the four Cortex-A76 of an RK3588). Work is split in fixed ranges, so the slowest core sets the pace.
- **Start the workers first.** In your own program run `m_worker(&ctx, i)` for each core `i` from 1 to `M_CORES - 1` before the first `m_eval`; the context must start zeroed. Results are bit identical at every core count, so test at one core and deploy at four.

## Measuring

- **Five numbers, every time.** Decode tokens/s, prefill tokens/s, time to first token from a cold start, peak RAM, and binary size with code and weights separate.
- **Same everything for both engines.** Same board, quantization, thread count, context length and prompt as llama.cpp. Run three times, report the median, keep the raw JSON (`ggufc bench ... --json bench/results/`).
- **Don't expect faster decoding.** Decode is limited by memory bandwidth. The design wins on memory, code size and start-up, not per-token speed.

## Real-time systems

- **Keep the model out of the control loop.** A model decision takes hundreds of milliseconds. Let a fixed-rate loop on its own core act on the latest answer and fall back to a safe default when answers are late ([Vision](vision.md#two-loops)).
- **Budget the input size.** Cost grows with image tokens: a 256×256 frame decides in about 0.35 s, a 512×512 frame in about 1 s (frame and six questions, hosted). Measure on the target before choosing.
- **Give speech recognition its own cores.** In a voice agent the recognizer dominates the reply delay: on the development Mac, `--hear-cores 4` brings the median reply from 1.17 s to 620 ms.
