# Terminal recording of the README chat demo: the kernel image built from a GGUF boots
# in QEMU straight into a chat on its serial console. Render with: vhs docs/demo-chat.tape
# (needs the model in models/ and qemu-system-aarch64 with HVF).
Output docs/demo-chat.gif
Set Shell "bash"
Set FontSize 15
Set Width 1200
Set Height 720
Set Padding 16
Set TypingSpeed 30ms
Set Theme "Builtin Light"

Hide
Type "export PATH=$PWD/target/release:/opt/homebrew/opt/lld@22/bin:/opt/homebrew/opt/llvm/bin:$PATH PS1='$ ' && rm -rf out/demo-chat && ggufc convert models/qwen2.5-0.5b-instruct-q4_k_m.gguf --target targets/qemu-virt.toml --ctx 1024 --cores 4 -o out/demo-chat > /dev/null && ggufc image out/demo-chat > /dev/null && clear"
Enter
Sleep 60s
Show

Type "# A GGUF model compiled into an arm64 kernel image (Qwen2.5-0.5B Q4_K_M, 4 cores)"
Enter
Type "du -h out/demo-chat/build/image/model.img"
Enter
Sleep 1500ms
Type "# Boot it in QEMU: no Linux, no libc, no malloc. The model is the kernel."
Enter
Type "qemu-system-aarch64 -M virt -accel hvf -cpu host -smp 4 -m 1G -nographic -no-reboot \"
Enter
Type "  -kernel out/demo-chat/build/image/model.img -append max_tokens=120"
Enter
Sleep 3s
Type "Hi! Who are you?"
Sleep 500ms
Enter
Sleep 4s
Type "Write a haiku about a computer that boots straight into a language model."
Sleep 500ms
Enter
Sleep 4s
Type "And one about RAM that is known before the program runs."
Sleep 500ms
Enter
Sleep 4s
Type "/off"
Sleep 500ms
Enter
Sleep 3s
