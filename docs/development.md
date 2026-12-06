# Development

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)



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
docs/                 documentation pages, figures, demo recordings and the scripts that make them
spike/                the hand-written C the generator was checked against (frozen)
```

## Tests

```sh
cargo test --workspace                     # model tests are skipped without the GGUF
make -C runtime/kernels test               # SIMD kernels against the generic C kernels
make -C runtime/platform test              # the freestanding set against libm (sqrtf bit exact)
ggufc verify out/model --tag q4_k_m        # logits against llama.cpp (needs the reference set)
QUANTS="q8_0 q4_k_m" tests/parity/ref32.sh # build the reference set (R and N) with the pinned llama.cpp
python tests/parity/tok_compare.py out/model model.gguf   # token ids against llama.cpp
tests/drive/drive.sh out/drive             # decision builds: recorded drive, image vs hosted, and real time drives
```

## Contributing

- Small steps: one pass, one kernel or one template per change, with its test first.
- A new SIMD kernel needs a test against the generic C kernel on random inputs, including sizes that are not multiples of the SIMD width.
- Never loosen a tolerance to make a test pass: find the numeric cause.
- Generated C must compile with `-std=c99 -Wall -Wextra -Wpedantic -Werror` on gcc and clang, with no `malloc`, no variable length arrays and no recursion.
- Run `cargo test --workspace`, `cargo clippy --workspace -- -D warnings` and `ggufc verify` on the smallest model before sending a change.
- If you change anything under `runtime/`, regenerate `examples/prebuilt` (`examples/prebuilt/generate.sh`): CI checks they are up to date.
