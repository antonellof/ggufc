# Run it on a target

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)

Ready-made projects need only a C compiler and `make`; building your own needs Rust too.

| Where | How | Status |
|---|---|---|
| Your machine (macOS, Linux; arm64 or x86) | `examples/smollm2/run.sh`, `examples/qwen2.5/run.sh`: a native program and C library | Works |
| QEMU, booted as the kernel | `examples/qemu/run.sh model.gguf "question" [cores]` | Works: HVF on Apple silicon, KVM on arm64 Linux, TCG anywhere else (slow) |
| QEMU through stock U-Boot | `tests/image/uboot.sh` (U-Boot loads `boot.scr`, then `booti`) | Works, bit identical to hosted |
| RK3588 / RK3588S boards (Radxa Rock 5, Orange Pi 5, Radxa CM5, Turing RK1) | [`examples/rk3588`](../examples/rk3588): profile `targets/rk3588.toml`. U-Boot runs `boot.scr` and boots the model with `booti`; the console is the debug UART at 1500000 baud | Same boot path works in QEMU. Not yet run on hardware |
| Raspberry Pi 4 | [`examples/raspberry-pi`](../examples/raspberry-pi): profile `targets/raspi4.toml`. The Pi firmware loads the model as its kernel; all 4 cores start through the firmware's spin table; the console is the mini UART on GPIO 14/15 | Works and is bit identical to hosted in QEMU's `raspi4b` (1 and 4 cores). Not yet run on a real Pi |
| Firecracker, Cloud Hypervisor, Unikraft (one microVM per model or agent) | Planned: a `microvm` platform, with the weights shared read-only across VMs | Not started |

Ready-made generated projects for SmolLM2 and Qwen2.5 on each of these targets are in [`examples/prebuilt`](../examples/prebuilt). Their `weights.bin` files and the board images are downloads in the [release](https://github.com/antonellof/ggufc/releases/tag/v0.3.0). For those you need only a C compiler and `make`; no Rust and no GGUF.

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
