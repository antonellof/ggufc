# Terminal recording of the README Raspberry Pi 4 demo: a GGUF compiled into a kernel
# image for the Raspberry Pi 4 profile, booted in QEMU's raspi4b machine (emulated, TCG,
# 4 cores) straight into a chat on the mini UART. Render with: vhs docs/demo-pi4.tape
# (needs the model in models/, qemu-system-aarch64 and dtc).
Output docs/demo-pi4.gif
Set Shell "bash"
Set FontSize 15
Set Width 1200
Set Height 640
Set Padding 16
Set TypingSpeed 30ms
Set Theme "Builtin Light"

Hide
Type "export PATH=$PWD/target/release:/opt/homebrew/opt/lld@22/bin:/opt/homebrew/opt/llvm/bin:$PATH PS1='$ ' && rm -rf out/demo-pi4 && ggufc convert models/smollm2-135m-instruct-q8_0.gguf --target targets/raspi4.toml --ctx 512 --cores 4 -o out/demo-pi4 > /dev/null && make -s -C out/demo-pi4 image FREESTANDING=1 > /dev/null && dtc -I dts -O dtb -o out/demo-pi4/pi4.dtb tests/image/raspi3b/raspi4b-smp.dts 2> /dev/null && clear"
Enter
Sleep 40s
Show

Type "# SmolLM2-135M (Q8_0) compiled for the Raspberry Pi 4 (4x Cortex-A72) as a kernel image"
Enter
Type "du -h out/demo-pi4/build/image/model.img"
Enter
Sleep 1500ms
Type "# Boot it on an emulated Pi 4 (QEMU raspi4b, no KVM): the model is the kernel"
Enter
Type "qemu-system-aarch64 -M raspi4b -display none -monitor none -serial null -serial stdio \"
Enter
Type "  -dtb out/demo-pi4/pi4.dtb -kernel out/demo-pi4/build/image/model.img -append max_tokens=80"
Enter
Sleep 4s
Type "What is a Raspberry Pi?"
Sleep 500ms
Enter
Sleep 8s
Type "Give me one idea for a project with it."
Sleep 500ms
Enter
Sleep 9s
Type "/off"
Sleep 500ms
Enter
Sleep 2s
Ctrl+C
Sleep 2s
