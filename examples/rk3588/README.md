# RK3588 / RK3588S: U-Boot boots the model instead of Linux

This covers boards such as the Radxa Rock 5B, Orange Pi 5, Radxa CM5 and Turing RK1. The
board's U-Boot loads the compiled model with `booti`, exactly as it would load a Linux
kernel. The model answers on the debug UART.

Status: the same boot path (`boot.scr`, then `booti`, stock U-Boot) is bit identical to
the hosted build in QEMU (`tests/image/uboot.sh`). **The RK3588 profile has not yet run
on hardware.** The console address and the memory layout follow the SoC's documented map
and mainline U-Boot's defaults.

## Build

```sh
ggufc convert qwen2.5-0.5b-instruct-q4_k_m.gguf --target targets/rk3588.toml --ctx 2048 -o out/rk
ggufc image out/rk             # out/rk/build/image/model.img, out/rk/boot.scr
```

The profile computes on the four Cortex-A76 (`cpus = ["0x400", "0x500", "0x600",
"0x700"]`). U-Boot starts the image on an A55, so the image moves its main loop to the
first A76 and parks the A55. To keep the main loop on the boot A55 and compute on it
plus three A76, set `cpus = ["0x0", "0x400", "0x500", "0x600"]`. Which is faster will
be measured on the board. `/stats` on the console shows the main CPU.

## Boot media

Copy `out/rk/boot.scr` and `out/rk/build/image/model.img` to the first partition (FAT or
ext4) of an SD card or USB stick. U-Boot's distro boot finds `boot.scr` and runs it. For
the variant without linked weights (`make -C out/rk image-initrd`), also copy
`out/rk/weights.bin`. The script then loads it as the initrd.

Or write a ready card image: `ggufc sdcard -o rk.img out/rk/boot.scr
out/rk/build/image/model.img`, then `dd` it to the card. U-Boot must stay where the board
keeps it (SPI flash on most RK3588 boards).

Set the question, or leave it out to type questions on the console:

```
=> setenv ggufc_args "max_tokens=128 prompt=What is the capital of France?"
=> saveenv
```

## Console

Connect a 3.3 V USB serial adapter to the board's debug UART (UART2) and open it at
1500000 baud, for example `screen /dev/ttyUSB0 1500000`.
