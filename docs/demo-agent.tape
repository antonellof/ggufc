# Terminal recording of the README voice agent demo: a speech recognizer, a chat model
# and a TTS model compiled into one arm64 kernel image, booted in QEMU. QEMU's loader
# puts a spoken question in the image's RAM (QEMU has no way to feed a sound file to a
# virtio-sound input); the image hears it, answers, and speaks the answer through a
# virtio-sound device, which QEMU records to out/demo-agent.wav. docs/make_agent_video.sh
# puts the question and that recording under the video (docs/demo-agent.mp4).
# Render with: docs/make_agent_video.sh (builds the image and the question first; needs
# the models in models/, qemu-system-aarch64 with HVF, ld.lld, llvm-objcopy and vhs).
Output out/demo-agent-video.mp4
Output docs/demo-agent.gif
Set Shell "bash"
Set FontSize 15
Set Width 1200
Set Height 640
Set Padding 16
Set TypingSpeed 30ms
Set Framerate 25
Set Theme "Builtin Light"

Hide
Type "export PS1='$ ' N=$(( $(wc -c < out/demo-agent-q.f32) / 4 )) && rm -f out/demo-agent.wav && clear"
Enter
Sleep 1s
Show

Type "# Three models in one arm64 kernel image: Qwen3-ASR hears, Qwen2.5-0.5B answers, Soprano speaks"
Enter
Type "du -h out/demo-agent/build/image/model.img"
Enter
Sleep 1500ms
Type "# A spoken question (3.4 s) goes into the image's RAM with QEMU's loader; voice=1 speaks the answer"
Enter
Type "qemu-system-aarch64 -M virt -accel hvf -cpu host -smp 4 -m 3G -nographic -no-reboot \"
Enter
Type "  -global virtio-mmio.force-legacy=false -device virtio-sound-device,audiodev=snd,streams=1 \"
Enter
Type "  -audiodev wav,id=snd,path=out/demo-agent.wav,out.frequency=32000,out.channels=2 \"
Enter
Type "  -device loader,file=out/demo-agent-q.f32,addr=0xF0000000,force-raw=on \"
Enter
Type `  -kernel out/demo-agent/build/image/model.img -append "voice=1 audio=0xF0000000,$N"`
Enter
Sleep 14s
Type "/off"
Sleep 500ms
Enter
Sleep 2s
