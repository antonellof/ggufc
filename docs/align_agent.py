"""Builds the sound track of docs/demo-agent.tape.

    python3 docs/align_agent.py <video.mp4> <question.f32> <qemu.wav> <out.wav>

Two parts: the spoken question (float32 16 kHz, what the image was given) and the
answer the image spoke (QEMU's WAV recording of its virtio-sound device). The question
is heard first: it starts when the tape's comment about it is on screen (the fifth text
line), while the QEMU command is typed. The answer starts when its status line (dim gray
text after the cyan ">" line of the heard question) appears, as the image prints it just
before speaking. The video's clock runs fast while QEMU keeps the cores busy (frames are
dropped), so nothing is placed from the end of a part. Writes a 32 kHz stereo WAV with
silence elsewhere.
"""
import sys

import numpy as np

from align_voice import FIRST_AUDIO, RATE, fps, frames, rises


def main():
    video, question, wav, out = sys.argv[1:5]
    cyan, gray, lines = [], [], []
    for f in frames(video):
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        cyan.append(int(((b - r > 60) & (g > 200)).sum()))
        ink = (r + g + b) < 600
        n_ink = ink.sum(1)
        darkest = np.where(ink, r, 255).min(1)
        gray.append(int(((n_ink > 40) & (darkest >= 100)).sum()))
        rows = n_ink > 0
        lines.append(int((rows[1:] & ~rows[:-1]).sum()))  # text lines on screen
    hz = fps(video)
    c_up, g_up = rises(cyan, 20), rises(gray, 4)
    i_q = next(i for i, n in enumerate(lines) if n >= 5)
    i_a = next(i for i in g_up if i > c_up[0] + int(0.2 * hz))  # the status line after the heard question
    q16 = np.fromfile(question, dtype="<f4")
    q = np.interp(np.arange(len(q16) * 2) / 2.0, np.arange(len(q16)), q16)  # 16 -> 32 kHz
    q = np.clip(np.round(q * 32767.0), -32768, 32767).astype(np.int16)
    b = open(wav, "rb").read()
    answer = np.frombuffer(b[b.find(b"data") + 8:], dtype="<i2").reshape(-1, 2)
    t_q = i_q / hz + 0.3
    t_a = i_a / hz + FIRST_AUDIO
    print(f"question at {t_q:.2f} s for {len(q) / RATE:.2f} s (heard line at {c_up[0] / hz:.2f} s), answer at {t_a:.2f} s for {len(answer) / RATE:.2f} s")
    total = int(len(cyan) / hz * RATE) + RATE
    track = np.zeros((total, 2), np.int16)
    for t, part in ((t_q, np.stack([q, q], 1)), (t_a, answer)):
        i = int(round(t * RATE))
        track[i:i + len(part)] = part[: total - i]
    with open(out, "wb") as f:
        data = track.tobytes()
        f.write(b"RIFF" + (36 + len(data)).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little"))
        f.write((1).to_bytes(2, "little") + (2).to_bytes(2, "little") + RATE.to_bytes(4, "little") + (RATE * 4).to_bytes(4, "little"))
        f.write((4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + len(data).to_bytes(4, "little") + data)


if __name__ == "__main__":
    main()
