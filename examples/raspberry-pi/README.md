# Raspberry Pi 4: boot the model instead of Linux

The Pi's own firmware loads the compiled model as `kernel8.img` would be loaded, and the
model answers on the serial console. There's no Linux and no SD card root filesystem.

Status: the image boots and is bit identical to the hosted build in QEMU's `raspi4b`
machine, on 1 core and on 4 (`MACHINE=raspi4b CORES=4 tests/image/raspi3b/run.sh
model.gguf`). **It has not yet run on a real Pi.** The Pi 4's Cortex-A72 has no dotprod,
so the build uses the portable kernels. The image starts the other three cores through
the firmware's spin table.

## Build

```sh
ggufc convert smollm2-135m-instruct-q4_k_m.gguf --target targets/raspi4.toml --ctx 1024 --cores 4 -o out/pi4
ggufc image out/pi4            # out/pi4/build/image/model.img
```

## SD card

The card needs these files on a FAT32 partition:

- from the [Raspberry Pi firmware](https://github.com/raspberrypi/firmware/tree/master/boot):
  `start4.elf`, `fixup4.dat`, `bcm2711-rpi-4-b.dtb`
- `out/pi4/build/image/model.img`
- a `config.txt`:

  ```
  arm_64bit=1
  enable_uart=1
  kernel=model.img
  kernel_address=0x200000
  ```

- a `cmdline.txt` (one line): `max_tokens=128 prompt=What is the capital of France?`.
  Leave it empty to chat on the console instead. Each line is a turn of one
  conversation; `/reset` starts over. There is no power-off without PSCI: `/off` halts.

`ggufc sdcard` writes a whole card image from them, with no formatting tools needed:

```
ggufc sdcard -o pi4.img start4.elf fixup4.dat bcm2711-rpi-4-b.dtb config.txt cmdline.txt \
    out/pi4/build/image/model.img
dd if=pi4.img of=/dev/rdiskN bs=4m    # or Raspberry Pi Imager, "Use custom"
```

The card holds no Linux, and no root file system: five files, then the model.

## Console

Connect a 3.3 V USB serial adapter to GPIO 14 (TX), GPIO 15 (RX) and GND, and open it at
115200 baud, for example `screen /dev/ttyUSB0 115200`. Then power on the Pi.
