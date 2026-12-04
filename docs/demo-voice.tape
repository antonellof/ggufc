# Terminal recording of the README voice demo: a chat model and a TTS model compiled
# into one arm64 kernel image, booted in QEMU with a virtio-sound device; the answer is
# printed, then spoken. QEMU records the sound to out/demo-voice.wav, which
# docs/make_voice_video.sh puts under the recording (docs/demo-voice.mp4).
# Render with: vhs docs/demo-voice.tape (needs the models in models/, qemu-system-aarch64
# with HVF, ld.lld and llvm-objcopy).
Output out/demo-voice-video.mp4
Output docs/demo-voice.gif
Set Shell "bash"
Set FontSize 15
Set Width 1200
Set Height 640
Set Padding 16
Set TypingSpeed 30ms
Set Framerate 25
Set Theme "Builtin Light"

Hide
Type "export PATH=$PWD/target/release:/opt/homebrew/opt/lld@22/bin:/opt/homebrew/opt/llvm/bin:$PATH PS1='$ ' && rm -rf out/demo-voice out/demo-voice.wav && ggufc convert models/qwen2.5-0.5b-instruct-q4_k_m.gguf --voice models/soprano-1.1-80m-f32.gguf --mmproj models/mmproj-soprano-1.1-80m-f32.gguf --target targets/qemu-virt.toml --ctx 1024 --cores 4 -o out/demo-voice > /dev/null && ggufc image out/demo-voice > /dev/null && clear"
Enter
Sleep 150s
Show

Type "# A chat model (Qwen2.5-0.5B) and a voice (Soprano-80M) compiled into one arm64 kernel image"
Enter
Type "du -h out/demo-voice/build/image/model.img"
Enter
Sleep 1500ms
Type "# Boot it in QEMU with a sound card: no Linux, no audio stack. voice=1 speaks every answer."
Enter
Type "qemu-system-aarch64 -M virt -accel hvf -cpu host -smp 4 -m 1G -nographic -no-reboot \"
Enter
Type "  -global virtio-mmio.force-legacy=false -device virtio-sound-device,audiodev=snd,streams=1 \"
Enter
Type "  -audiodev wav,id=snd,path=out/demo-voice.wav,out.frequency=32000,out.channels=2 \"
Enter
Type "  -kernel out/demo-voice/build/image/model.img -append voice=1"
Enter
Sleep 3s
Type "Hi! Who are you, in two short sentences?"
Sleep 500ms
Enter
Sleep 9s
Type "/say The model is the kernel. And now it can speak."
Sleep 500ms
Enter
Sleep 6s
Type "/off"
Sleep 500ms
Enter
Sleep 2s
