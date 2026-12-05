#!/usr/bin/env python3
"""Demo video of recorded real time drives (sim.py without --lockstep): the 3D chase view
of the car, the camera frame the model looks at with the last decision's answers, and
the car's console as it arrived, side by side, at the recorded wall clock times.

usage: video.py OUT.mp4 "RUN_DIR|TITLE[|CARD]" ...]
  TITLE: the console's title bar (short); CARD: the title card before the run
Everything shown comes from the run's log: car states per tick, console lines with
their arrival times, the frames sent. Console lines at 20 Hz (V) are summarized in the
pane's status line; every other line is shown as it came.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import world as W  # noqa: E402

FPS = 30
VW, VH = 1920, 1080
LW = 1200  # left column
MONO = "/System/Library/Fonts/Menlo.ttc"
SANS = "/System/Library/Fonts/HelveticaNeue.ttc"
VERB_COL = {"GO": (60, 190, 90), "SLOW": (235, 170, 40), "STOP": (225, 60, 50)}
NAMES = ["car", "person", "red", "green", "left", "right"]
LABEL = {"car": "car ahead", "person": "person on road", "red": "light red", "green": "light green", "left": "curve left", "right": "curve right"}
ON = [0.60, 0.55, 0.60, 0.60, 0.65, 0.65]


def font(path, size, index=0):
    return ImageFont.truetype(path, size, index=index)


F_MONO = font(MONO, 17)
F_MONO_S = font(MONO, 15)
F_SANS = font(SANS, 26)
F_SANS_B = font(SANS, 34, 1)
F_SANS_S = font(SANS, 20)
F_BIG = font(SANS, 54, 1)


class Run:
    def __init__(self, d, title, card=None):
        self.title = title
        self.card = card or title
        recs = [json.loads(line) for line in open(Path(d) / "log.jsonl")]
        self.meta = next(r for r in recs if r["k"] == "meta")
        self.summary = next(r for r in recs if r["k"] == "summary")
        self.ticks = [r for r in recs if r["k"] == "tick"]
        self.lines = [(r["t"], r["s"]) for r in recs if r["k"] == "line"]
        self.events = [(r["t"], r["ev"]) for r in recs if r["k"] == "event"]
        self.frames = np.load(Path(d) / "frames.npz")
        self.tick_t = np.array([r["t"] for r in self.ticks])
        self.line_t = np.array([t for t, _ in self.lines])
        self.end = self.lines[-1][0] + 2.0
        self.world = W.World()

    def at(self, tv):
        i = int(np.searchsorted(self.tick_t, tv, side="right")) - 1
        j = int(np.searchsorted(self.line_t, tv, side="right"))
        return (self.ticks[i] if i >= 0 else None), self.lines[:j]


def pretty(line):
    """A D line as two pane lines."""
    f = line.split()
    kv = dict(x.split("=", 1) for x in f[5:] if "=" in x)
    head = f"decision {f[1]:>3}  frame t={int(f[2]) * W.DT:6.2f}s  {int(f[3]) / 1000:5.0f} ms  -> {f[4]} ({kv.get('why', '')})"
    probs = "  " + "  ".join(f"{k} {float(kv[k]):.2f}" for k in NAMES)
    return [(head, VERB_COL.get(f[4], (220, 220, 220))), (probs, (170, 175, 185))]


def terminal(img, x0, y0, w, h, title, lines, tv):
    d = ImageDraw.Draw(img)
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(16, 18, 22))
    d.rectangle([x0, y0, x0 + w, y0 + 38], fill=(44, 46, 52))
    for i, c in enumerate(((237, 106, 94), (245, 191, 79), (98, 197, 84))):
        d.ellipse([x0 + 14 + i * 22, y0 + 12, x0 + 28 + i * 22, y0 + 26], fill=c)
    d.text((x0 + 90, y0 + 9), title, font=F_MONO_S, fill=(200, 200, 205))
    rows = []
    last_v = None
    for _, s in lines:
        if s.startswith("V "):
            last_v = s
        elif s.startswith("D "):
            rows += pretty(s)
        else:
            rows.append((s, (215, 215, 220)))
    lh = 22
    n = (h - 38 - 60) // lh
    y = y0 + 48
    for s, col in rows[-n:]:
        d.text((x0 + 14, y), s[:78], font=F_MONO_S, fill=col)
        y += lh
    # the reflex loop's last reply, refreshed at 20 Hz
    d.rectangle([x0, y0 + h - 50, x0 + w, y0 + h], fill=(30, 33, 40))
    if last_v:
        f = last_v.split()
        d.text((x0 + 14, y0 + h - 40), f"reflex 20 Hz  tick {f[1]:>5}  {f[2]:4s}  steer {int(f[3]):+4d} mrad  {f[5]:>3} us", font=F_MONO_S,
               fill=VERB_COL.get(f[2], (200, 200, 200)))


def bar_panel(img, x0, y0, lines, run, tick):
    d = ImageDraw.Draw(img)
    dec = [s for _, s in lines if s.startswith("D ")]
    # the frame the model looks at now (the last one sent)
    frame_ticks = [r["tick"] for r in run.ticks if r["frame"] and tick is not None and r["tick"] <= tick["tick"]]
    if frame_ticks:
        key = f"t{frame_ticks[-1]:06d}"
        if key in run.frames:
            cam = Image.fromarray(run.frames[key]).resize((320, 320), Image.Resampling.NEAREST)
            img.paste(cam, (x0, y0 + 40))
    d.text((x0, y0 + 4), f"camera -> model ({run.meta['frame']}x{run.meta['frame']})", font=F_SANS_S, fill=(230, 230, 235))
    bx = x0 + 370
    d.text((bx, y0 + 4), "last decision: P(yes), white mark = rule threshold", font=F_SANS_S, fill=(230, 230, 235))
    if dec:
        f = dec[-1].split()
        kv = dict(x.split("=", 1) for x in f[5:] if "=" in x)
        for i, k in enumerate(NAMES):
            p = float(kv[k])
            y = y0 + 44 + i * 46
            d.text((bx, y + 6), LABEL[k], font=F_SANS_S, fill=(220, 220, 225))
            x1 = bx + 170
            d.rectangle([x1, y + 4, x1 + 380, y + 34], fill=(45, 48, 55))
            col = (235, 170, 40) if p >= ON[i] else (110, 150, 200)
            d.rectangle([x1, y + 4, x1 + int(380 * p), y + 34], fill=col)
            tx = x1 + int(380 * ON[i])
            d.line([tx, y, tx, y + 38], fill=(240, 240, 240), width=2)
            d.text((x1 + 390, y + 6), f"{p:.2f}", font=F_SANS_S, fill=(230, 230, 235))
        d.text((bx, y0 + 44 + 6 * 46 + 4), f"decision {f[1]}: {int(f[3]) / 1000:.0f} ms (frame, 6 questions)", font=F_SANS_S, fill=(170, 175, 185))


def frame(run, tv, total_label):
    tick, lines = run.at(tv)
    img = Image.new("RGB", (VW, VH), (24, 26, 31))
    d = ImageDraw.Draw(img)
    # chase view
    if tick:
        w = W.World.from_state(tick["state"], run.world)
        img.paste(W.chase_camera(w, LW, 675), (0, 0))
        st, verb = tick["state"], tick["verb"]
        d.rounded_rectangle([20, 20, 300, 120], radius=14, fill=(0, 0, 0))
        d.text((40, 30), f"{st['v'] * 3.6:4.1f} km/h", font=F_SANS_B, fill=(240, 240, 240))
        d.text((40, 78), f"sim t {st['t']:6.2f} s", font=F_SANS_S, fill=(190, 190, 195))
        d.rounded_rectangle([LW - 230, 20, LW - 20, 100], radius=14, fill=VERB_COL.get(verb, (90, 90, 90)))
        d.text((LW - 125, 60), verb, font=F_BIG, fill=(255, 255, 255), anchor="mm")
        evs = [e for t, e in run.events if t <= tv and tv - t < 3.0]
        if evs:
            d.rounded_rectangle([20, 600, 20 + 18 * len(evs[-1]) + 40, 655], radius=12, fill=(0, 0, 0))
            d.text((40, 610), "scene: " + evs[-1], font=F_SANS, fill=(255, 220, 120))
    # camera and answers
    bar_panel(img, 30, 695, lines, run, tick)
    # console
    terminal(img, LW + 20, 20, VW - LW - 40, VH - 40 - 70, run.title, lines, tv)
    d.text((LW + 20, VH - 75), "Vision-Jev 0.8B (Q8_0) compiled to C by ggufc", font=F_SANS_S, fill=(200, 200, 205))
    d.text((LW + 20, VH - 45), total_label, font=F_SANS_S, fill=(150, 155, 165))
    return img


def card(text, sub):
    img = Image.new("RGB", (VW, VH), (16, 18, 22))
    d = ImageDraw.Draw(img)
    d.text((VW // 2, VH // 2 - 40), text, font=F_BIG, fill=(240, 240, 240), anchor="mm")
    for i, s in enumerate(sub):
        d.text((VW // 2, VH // 2 + 40 + i * 36), s, font=F_SANS, fill=(170, 175, 185), anchor="mm")
    return img


def main():
    out = sys.argv[1]
    runs = [Run(*a.split("|", 2)) for a in sys.argv[2:]]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for run in runs:
        s = run.summary
        dm = s.get("decision_ms", {})
        sub = [f"model decisions at about {1000 / dm.get('p50', 1000):.1f} Hz (p50 {dm.get('p50', 0):.0f} ms, max {dm.get('max', 0):.0f} ms), reflex loop at 20 Hz",
               "real time: the car never waits for the model; the video runs at the recorded times"]
        c = card(run.card, sub)
        for _ in range(FPS * 3):
            ff.stdin.write(c.tobytes())
        label = (f"decisions p50 {dm.get('p50', 0):.0f} / p99 {dm.get('p99', 0):.0f} / max {dm.get('max', 0):.0f} ms, "
                 f"reflex max {s.get('reflex_us', {}).get('max', 0):.0f} us, late {s['late_replies']}")
        n = int(run.end * FPS)
        for k in range(n):
            ff.stdin.write(frame(run, k / FPS, label).tobytes())
            if k % (FPS * 10) == 0:
                print(f"{run.title}: {k / FPS:5.1f} / {run.end:5.1f} s", file=sys.stderr)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
