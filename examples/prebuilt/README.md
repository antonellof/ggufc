# Ready-made examples

These are generated C projects for common model and target pairs, already compiled from
the GGUF by `ggufc convert`. You don't need Rust or the GGUF file: a C compiler,
`make` and the model's `weights.bin` are enough. `generate.sh` rebuilds them all; the
output is deterministic, so the files only change when the compiler does. CI regenerates them on every push
from the two GGUF files attached to the v0.2.0 release and fails if they differ from what is
committed.

| Directory | Model | Target | Build | Tested |
|---|---|---|---|---|
| `smollm2-135m-q4_k_m-portable-c` | SmolLM2-135M-Instruct, Q4_K_M | any CPU (plain C99) | `make` | macOS arm64 |
| `smollm2-135m-q4_k_m-arm64` | SmolLM2-135M-Instruct, Q4_K_M | arm64 with dotprod (Apple silicon, Cortex-A76 and later) | `make` | macOS arm64 |
| `qwen2.5-0.5b-q4_k_m-arm64` | Qwen2.5-0.5B-Instruct, Q4_K_M | same | `make` | macOS arm64 |
| `smollm2-135m-q4_k_m-qemu` | SmolLM2-135M-Instruct, Q4_K_M | QEMU `virt`, kernel image, 4 cores | `make image` | QEMU + HVF |
| `qwen2.5-0.5b-q4_k_m-qemu` | Qwen2.5-0.5B-Instruct, Q4_K_M | same | `make image` | QEMU + HVF |
| `smollm2-135m-q4_k_m-raspi4` | SmolLM2-135M-Instruct, Q4_K_M | Raspberry Pi 4, kernel image | `make image` | QEMU `raspi4b`; not on a real Pi yet |
| `smollm2-135m-q4_k_m-rk3588` | SmolLM2-135M-Instruct, Q4_K_M | RK3588, kernel image for U-Boot | `make image` | builds; not on hardware yet |
| `qwen2.5-0.5b-q4_k_m-rk3588` | Qwen2.5-0.5B-Instruct, Q4_K_M | same | `make image` | builds; not on hardware yet |

All examples use a 2048-token context. `convert.txt` in each directory gives its exact
RAM and the kernels it uses.

## Weights

`weights.bin` is over GitHub's 100 MB file limit, so it's a release download instead
of a file in git. It's the same file for every target of a model:

```sh
curl -L -o examples/prebuilt/smollm2-135m-q4_k_m-arm64/weights.bin https://github.com/antonellof/ggufc/releases/download/v0.2.0/smollm2-135m-q4_k_m-weights.bin
curl -L -o examples/prebuilt/qwen2.5-0.5b-q4_k_m-arm64/weights.bin https://github.com/antonellof/ggufc/releases/download/v0.2.0/qwen2.5-0.5b-q4_k_m-weights.bin
```

Or with the GitHub CLI: `gh release download v0.2.0 --repo antonellof/ggufc -p 'smollm2-*-weights.bin'`.

Copy it into every directory of that model you use. `model.h` holds its CRC-32 and the
release holds `SHA256SUMS`. You can also rebuild it byte for byte with `ggufc convert`
from the GGUF.

## Run

```sh
cd examples/prebuilt/smollm2-135m-q4_k_m-arm64
make && ./build/model -p "What is the capital of France?"
```

As a kernel in QEMU (Apple silicon with HVF; use `-accel kvm` on arm64 Linux):

```sh
cd examples/prebuilt/qwen2.5-0.5b-q4_k_m-qemu
make image
qemu-system-aarch64 -M virt -accel hvf -cpu host -smp 4 -m 1G -nographic -no-reboot \
  -kernel build/image/model.img -append "shutdown=1 prompt=What is the capital of France?"
```

To build the images you need clang, ld.lld and llvm-objcopy. The release also holds
ready images for the boards:

- `smollm2-135m-q4_k_m-raspi4-model.img`: rename it to `model.img` and follow
  [examples/raspberry-pi](../raspberry-pi).
- `smollm2-135m-q4_k_m-rk3588-model.img` with `smollm2-135m-q4_k_m-rk3588-boot.scr`:
  rename them to `model.img` and `boot.scr` and follow [examples/rk3588](../rk3588).

## Licenses

The generated code is under this repository's license. The weights are converted from
the original models and keep those models' licenses:

- SmolLM2-135M-Instruct, Hugging Face, Apache License 2.0:
  https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
- Qwen2.5-0.5B-Instruct, Alibaba Cloud (Qwen team), Apache License 2.0:
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
