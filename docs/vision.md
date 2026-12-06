# Vision and real-time decisions

[README](../README.md) · [Overview](overview.md) · [Kernel image](kernel-image.md) · [Targets](targets.md) · [Library](library.md) · [Speech](speech.md) · [Vision](vision.md) · [Robot](robot.md) · [Correctness](correctness.md) · [Performance](performance.md) · [Best practices](best-practices.md) · [Development](development.md)



## The vision tower

`ggufc convert model.gguf --mmproj mmproj.gguf [--image-size 256x256]` compiles a Qwen3.5 vision-language model with its vision tower (a 12-block ViT and the patch merger). The frame size is fixed at compile time (512×512 by default: 256 image tokens; 256×256: 64). `m_see_encode` turns one RGB8 frame into image rows and `m_eval_image` evaluates them at their M-RoPE positions; the tower's state is one static `m_see`. Against a float64 reference its embeddings are 90-100 dB SNR (F32), where llama.cpp gives 46-51 dB; with llama.cpp's Q8_0 projector the two are equally close (`tests/parity/vjev_vis_compare.py`).

## Decision heads

[Vision-Jev](https://github.com/LMDHQ-0420/Vision-Jev) adds calibrated decision heads to Qwen3.5-0.8B: given a camera frame and a question, its *noul* head gives a probability for "yes" instead of generated text. GGUFC compiles the backbone, the vision tower and that head into one C program and adds a small runtime for acting on the answers in real time.

### Building it

 The weights come from Hugging Face ([LMDHQ-0420/vision-jev](https://huggingface.co/LMDHQ-0420/vision-jev), on top of `Qwen/Qwen3.5-0.8B`):

```sh
python tests/parity/vjev_merge.py Qwen3.5-0.8B vision-jev-0.8b vjev-merged    # LoRA merged into the base, F32
python convert_hf_to_gguf.py vjev-merged --outtype f32 --outfile vjev-0.8b-f32.gguf
llama-quantize vjev-0.8b-f32.gguf vjev-0.8b-q8_0.gguf Q8_0
python convert_hf_to_gguf.py vjev-merged --mmproj --outtype q8_0 --outfile mmproj-vjev-0.8b-q8_0.gguf
python tools/vjev_heads.py vision-jev-0.8b vjev-heads-0.8b.gguf               # the decision head as a small GGUF
ggufc convert vjev-0.8b-q8_0.gguf --mmproj mmproj-vjev-0.8b-q8_0.gguf --decide vjev-heads-0.8b.gguf \
    --image-size 256x256 --target targets/host-neon.toml --cores 6 --ctx 512 -o out/vjev
```

(`convert_hf_to_gguf.py` and `llama-quantize` are llama.cpp's; `vjev_heads.py` needs its `gguf-py`.) The program's RAM is 81 MiB at 256×256 and 109 MiB at 512×512 (context 512), all static.

### One frame, many questions

 `m_decide_frame(&ctx, &see, rgb)` runs the vision tower and evaluates the system turn and the image once; the system turn is evaluated only after `m_init` and restored for every later frame. `m_decide_noul(&ctx, state, question, &p)` restores the state after the image and evaluates only the question, so every further question costs a few dozen tokens. The decoder's recurrent DeltaNet state is snapshotted, and the KV cache needs no copy because entries past the snapshot are never read.

### Two loops

 One model decision is too slow for control, so the runtime has two loops:

- the *decider* runs on the model's cores: it takes the latest posted frame and answers every question about it, one decision in flight at a time;
- the *reflex loop* runs on its own core at a fixed rate, posts frames and reads the latest answers. It never waits for the model. Without a decision for too long it falls back to a safe default.

`m_tick_post`, `m_tick_step` and `m_tick_read` are the mailbox between them (two counters and double-buffered answers, no locks). Hosted, the reflex loop is a thread; in the kernel image it is one more CPU, started with PSCI like the model's cores.

```c
static m_ctx ctx; static m_see see; static m_tick box;   /* all static, sizes printed by ggufc */

/* direct use: one frame, then any number of questions */
m_decide_frame(&ctx, &see, rgb);                          /* M_SEE_W x M_SEE_H RGB8 */
m_decide_noul(&ctx, NULL, "Is the traffic light red?", &p_red);

/* two loops: the decider on the model's core 0 (cores 1.. run m_worker) ... */
for (;;) m_tick_step(&ctx, &see, &box);                   /* 1 when it answered a frame */
/* ... and the reflex loop on another core, every tick */
box.nq = 2; box.q[0] = "Is the traffic light red?"; box.q[1] = "Is there a person standing on the road ahead?";
if (want_frame) m_tick_post(&box, camera_rgb, tick);     /* 0 while a decision is in flight */
if (m_tick_read(&box, p, &frame_tick, &err) > seen) { /* new answers p[0..nq-1] */ }
```

## The driving demo

 [`tests/drive`](../tests/drive) is a deterministic driving simulator with its own small 3D renderer (flat-shaded polygons, no assets). The scene has a winding road, a red light that turns green after the car has waited at it, a person who steps off the road after the car stops, a parked car that drives off, and a second, green light. The car side is [`runtime/decide/drive.c`](../runtime/decide/drive.c), copied into every decision build:

- the decider asks six questions per frame: car ahead, person on the road, light red, light green, curve left, curve right;
- the reflex loop answers every 20 Hz sensor tick with GO, SLOW or STOP from a C rule table with hysteresis per question. It stops for a person or a car ahead and slows for curves. For a red light that beats green, it slows within 40 m of the map's next stop line and stops within 11 m;
- steering is lane keeping on a lane sensor. The stop line distance comes from the map: the model judges what the light shows, not where to stop.

They talk over one line protocol, so the same simulator drives the hosted program (`model -J frame.rgb`, over stdin and stdout) and the kernel image (boot argument `drive=0xf0000000`, over the serial console). Frames go through shared memory, as a camera writes into a buffer: QEMU's guest RAM is a file the simulator maps.

```sh
ggufc convert vjev-0.8b-q8_0.gguf --mmproj mmproj-vjev-0.8b-q8_0.gguf --decide vjev-heads-0.8b.gguf \
    --image-size 256x256 --target targets/qemu-virt-3g.toml --cores 6 --ctx 512 -o out/drive
tests/drive/drive.sh out/drive          # recorded drive (image vs hosted), then real time drives
docs/make_drive_video.sh out/drive      # the video from the real time drives
python tests/drive/sim.py --hosted out/drive/build/model --out out/run    # one drive by hand
```

Measured on an Apple M5 Max (Q8_0 model and tower, 6 model cores, 256×256 frames, 6 questions per frame; raw results in [`tests/drive/results/`](../tests/drive/results/)):

| | hosted (macOS) | kernel image (QEMU + HVF) |
|---|---|---|
| model decision: frame + 6 questions, p50 / p99 / max | 348 / 372 / 408 ms | 408 / 423 / 480 ms |
| reflex reply to a sensor tick, p50 / p99 / max | 1 / 11 / 24 µs | 1 / 471 / 553 µs (each console byte traps to QEMU) |
| replies that missed their 50 ms tick | 0 of 2303 | 0 of 2260 |
| the drive | 115 s, no collision, every stop and restart | 113 s, the same |
| launch to ready | | 0.28 s |

The cost of one decision by frame size, hosted (steady state; the first frame pays the weights' page-in):

| frame | image tokens | vision tower + image | each question | frame + 6 questions |
|---|---|---|---|---|
| 512×512 | 256 | 729 ms | 41 ms | 0.98 s |
| 384×384 | 144 | 328 ms | 40 ms | 0.57 s |
| 256×256 | 64 | 120 ms | 38 ms | 0.35 s |

The work is split across cores the same way at any core count, so answers are bit identical at 1 and 6 cores.

## Checks

- **Recorded drive:** in lockstep (virtual time, a decision applied a fixed number of ticks after its frame), the kernel image and the hosted freestanding build drive the whole course bit identically: 2154 ticks, 239 decisions, every answer's float bits, every reply, frame and car state (`tests/drive/compare.py`).
- **Backbone:** Vision-Jev's decoder passes the same gates as the other models on 32 prompts. F32 within 1e-3 of llama.cpp (1.3e-4 NEON); Q8_0 through the McNemar / Mann-Whitney / KL gate (p 0.50 / 0.63, KL 1.2e-3).
- **Decisions:** in F32, the prompt ids equal Hugging Face's processor on 64 questions, and the answers equal a float64 run of the original PyTorch model (KL below 1e-8, every decision the same). In Q8_0, GGUFC flips no decision of the float64 run and llama.cpp with the same files flips one; KL 2.2e-3 against llama.cpp's 2.1e-3 (`tests/parity/vjev_decide_compare.py`).

## Limits

- **Accuracy:** the model is right on about 70% of yes/no questions about simple synthetic scenes, at every frame size we tried (`tests/parity/vjev_scenes.py`, `vjev_size_compare.py`). In the drive it sees red lights (0.98-0.99), green lights (0.99) and nearby cars (0.78-0.86) well. It sometimes reads a distant parked car as a person and red tail lights as a red light; the video shows both.
- **Frame size:** 256×256 is the only size that fits a 500 ms decision. Its answers differ from 512×512 on 17% of the scene questions; where they differ, 256×256 matches the ground truth 29 times and 512×512 20 times.
- **Hardware:** this is a simulator on a development Mac. Board latency, a real camera and real sensors are still to do.
