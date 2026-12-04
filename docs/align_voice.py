"""Aligns the sound QEMU recorded during docs/demo-voice.tape with the video.

    python3 docs/align_voice.py <video.mp4> <qemu.wav> <say samples> <out.wav>

QEMU's WAV backend writes only the samples the image played, back to back: the spoken
answer, then the /say sentences (<say samples> long, from the hosted build). In the
video, the answer starts to be spoken when its status line (dim gray text) appears, and
each spoken part ends when the next prompt (cyan) appears: the image prints it once the
device has taken the last period. Writes the WAV with silence where nothing was spoken.
"""
import subprocess
import sys

import numpy as np

RATE, FIRST_AUDIO, DEVICE_LAG = 32000, 0.14, 0.13  # seconds: measured first audio; 2 periods in the device


def frames(path, w=1200, h=640):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            return
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3).astype(np.int16)


def fps(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", path],
                       capture_output=True, text=True).stdout.strip()
    a, b = r.split("/")
    return int(a) / int(b)


def rises(counts, min_jump):
    """Frame indices where a count goes up by at least min_jump and stays up."""
    out = []
    for i in range(1, len(counts) - 3):
        if counts[i] - counts[i - 1] >= min_jump and min(counts[i:i + 3]) >= counts[i - 1] + min_jump:
            out.append(i)
    return out


def main():
    video, wav, say, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    gray, cyan = [], []
    for f in frames(video):
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        # pixel rows of dim gray text only: many non white pixels, none darker than gray
        ink = (r + g + b) < 600
        n_ink = ink.sum(1)
        darkest = np.where(ink, r, 255).min(1)
        gray.append(int(((n_ink > 40) & (darkest >= 100)).sum()))
        cyan.append(int(((b - r > 60) & (g > 200)).sum()))
    hz = fps(video)
    g_up, c_up = rises(gray, 4), rises(cyan, 20)
    b = open(wav, "rb").read()
    pcm = np.frombuffer(b[b.find(b"data") + 8:], dtype="<i2").reshape(-1, 2)
    answer, sayp = pcm[: len(pcm) - say], pcm[len(pcm) - say:]
    # status lines: the boot hint is the first gray text, the answer's status the next;
    # prompts: after the boot hint, after the spoken answer, after the spoken /say
    t_answer = g_up[1] / hz + FIRST_AUDIO
    t_say_end = c_up[2] / hz - DEVICE_LAG
    # the video's clock and the WAV's differ by a few tenths of a second over the answer:
    # never start the /say part before the answer's audio ends
    t_say = max(t_say_end - say / RATE, t_answer + len(answer) / RATE + 0.05)
    print(f"gray rises {[round(i / hz, 2) for i in g_up]}, cyan rises {[round(i / hz, 2) for i in c_up]}")
    print(f"answer spoken at {t_answer:.2f} s for {len(answer) / RATE:.2f} s (prompt at {c_up[1] / hz:.2f} s); /say at {t_say:.2f} s for {say / RATE:.2f} s")
    total = int(len(gray) / hz * RATE) + RATE
    track = np.zeros((total, 2), np.int16)
    for t, part in ((t_answer, answer), (t_say, sayp)):
        i = int(round(t * RATE))
        track[i:i + len(part)] = part[: total - i]
    with open(out, "wb") as f:
        data = track.tobytes()
        f.write(b"RIFF" + (36 + len(data)).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little"))
        f.write((1).to_bytes(2, "little") + (2).to_bytes(2, "little") + RATE.to_bytes(4, "little") + (RATE * 4).to_bytes(4, "little"))
        f.write((4).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + len(data).to_bytes(4, "little") + data)


if __name__ == "__main__":
    main()
