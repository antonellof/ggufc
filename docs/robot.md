# A robot with several images

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)

[![A robot dog driven by three kernel images](https://img.youtube.com/vi/Me2sC8PvpGU/hqdefault.jpg)](https://youtu.be/Me2sC8PvpGU)

One model per job, each in its own kernel image, connected by one shared memory: the blackboard. In the demo three images, each in its own QEMU VM with no operating system, drive a simulated Unitree Go2 robot dog in [MuJoCo](https://mujoco.org) by voice.

| Image | Job | Inside | Reads | Writes |
|---|---|---|---|---|
| Ears and voice | hears commands, speaks replies | Qwen3-ASR 0.6B + Soprano 80M (`talk=1 ears=1`) | the reply | what it heard |
| Brain | chooses an action and a reply | Llama 3.2 1B (`-DM_AREA_BRAIN`, `brain=1`) | what was heard, the scene | the action, the reply |
| Legs | walks, turns, stops, sits | no model: a trot and steering in C (28 KB) | the action, the body's pose, the scene | joint targets |

The body (`tests/brain/dog.py`) writes its pose every 20 ms and its head camera ten times a second, and applies the legs' joint targets with a PD loop, as the Go2's motor drivers do.

## The blackboard

`runtime/platform/bb.h`: a fixed layout in one memory region. Each slot (heard, say, intent, scene, pose, motion, camera frame) has one writer and is read without locks (a sequence counter tells a reader to retry a half-written value). Each area also has an event ring, which readers follow at their own pace; a reader that falls behind is told how many events it lost. Between QEMU VMs the region is a file that every VM maps as a memory node of its own (`-object memory-backend-file,share=on` with `-numa`); host programs map the same file.

## The brain never writes free text for actions

`runtime/robot/cortex.h` asks the model for `ACTION: ... | SAY: ...`, but the action is not generated: after `ACTION:` every allowed action is scored by the model (the sum of its tokens' log probabilities) and the most likely one is taken. The answer is always a valid action, the same for the same input. The scene goes into the prompt in words ("the red ball, 2.5 m ahead; a person in a yellow shirt, 5.6 m ahead"), which is what lets "go to the man in the yellow shirt" work.

## Run it

Needs MuJoCo (`pip install mujoco`), a clone of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), QEMU, `ld.lld` and the models.

```sh
make -C runtime/robot                                    # legs image (and its hosted twin)
ggufc convert Llama-3.2-1B-Instruct-Q8_0.gguf --target targets/qemu-virt-3g.toml --ctx 1024 --cores 4 -o out/robot-brain
make -C out/robot-brain image IMAGE_DEFS="-DM_AREA_BRAIN -I$PWD/runtime/robot"
ggufc convert smollm2-135m-instruct-q8_0.gguf --target targets/qemu-virt-3g.toml --ctx 512 \
  --voice soprano-1.1-80m-f32.gguf --mmproj mmproj-soprano-1.1-80m-f32.gguf \
  --hear Qwen3-ASR-0.6B-Q8_0.gguf --hear-mmproj mmproj-Qwen3-ASR-0.6B-Q8_0.gguf -o out/robot-ears
make -C out/robot-ears image
GGUFC_MENAGERIE=path/to/mujoco_menagerie tests/brain/robot.sh out/robot-brain out/robot-ears commands.f32 100 out/robot/run
```

`commands.f32` is the microphone: float32 16 kHz samples. `tests/brain/bbwatch.py` records everything that crosses the blackboard and the three consoles, with host times.

## Tests

- `tests/brain/legs.sh`: the legs image in QEMU and the same code on the host give identical body states and camera frames over a 40 s run.
- `tests/brain/dog.sh`: the body and the trot, in lockstep, twice identical, and in real time.
- `runtime/platform/test_bb.c`: the blackboard under concurrent writers and readers (in CI).

## What is simulated

The body, the positions of the objects (written by the simulator until a vision image reads the head camera) and, in the video, the voice giving the commands (macOS speech). The ears image also links a small chat model it does not use in this mode. The models and every decision are real.
