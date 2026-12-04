# Terminal recording of the README demo: a GGUF compiled to an arm64 kernel image and
# booted in QEMU. Render with: vhs docs/demo-qemu.tape (needs the model in models/).
Output docs/demo-qemu.gif
Set Shell "bash"
Set FontSize 15
Set Width 1200
Set Height 640
Set Padding 16
Set TypingSpeed 35ms
Set Theme "Builtin Light"

Hide
Type "export PATH=$PWD/target/release:/opt/homebrew/Cellar/lld@22/22.1.8/bin:/opt/homebrew/opt/llvm/bin:$PATH PS1='$ ' && rm -rf out/demo && clear"
Enter
Show

Type "# 1. Compile a GGUF into C for a QEMU arm64 machine with 4 cores"
Enter
Type "ggufc convert models/qwen2.5-0.5b-instruct-q4_k_m.gguf --target targets/qemu-virt.toml --ctx 1024 --cores 4 -o out/demo"
Enter
Sleep 4s
Type "# 2. Build the C into a bootable kernel image (no Linux, no libc, no malloc)"
Enter
Type "ggufc image out/demo > /dev/null && ls -lh out/demo/build/image/model.img"
Enter
Sleep 10s
Type "clear"
Enter
Type "# 3. Boot it: the model is the kernel"
Enter
Type "qemu-system-aarch64 -M virt -accel hvf -cpu host -smp 4 -m 1G -nographic -no-reboot \"
Enter
Type "  -kernel out/demo/build/image/model.img \"
Enter
Type "  -append 'shutdown=1 max_tokens=96 prompt=Explain in two sentences what a compiler does.'"
Enter
Sleep 9s
