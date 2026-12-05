#!/usr/bin/env python3
"""Randomized synthetic road scenes with ground truth, at two frame sizes, for the
frame size decision (how often 64 image tokens change a noul answer given at 256).

usage: vjev_scenes.py OUT_DIR [N] [SEED] [SIZES]   (SIZES: comma list, default 512,256)
  -> OUT_DIR/img512/sNNN.png, OUT_DIR/img256/sNNN.png (the same scene drawn at 1024 and
     reduced with a box filter, as an antialiased renderer would), OUT_DIR/rgb512/,
     OUT_DIR/rgb256/ (raw RGB8 for the C drivers), OUT_DIR/noul512.jsonl,
     OUT_DIR/noul256.jsonl (6 questions per scene) and OUT_DIR/truth.jsonl.

Objects vary in kind (car, person, none), distance (size and height follow a simple
perspective, far ones are a few pixels at 256), lateral offset, car color; traffic
light red, green or none; the road curves left, right or not.
"""
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024  # drawing size
HZ = 0.43  # horizon height, fraction of the frame
QUESTIONS = [
    ("car", "Is there a car on the road directly ahead?"),
    ("person", "Is there a person standing on the road ahead?"),
    ("red", "Is the traffic light red?"),
    ("green", "Is the traffic light green?"),
    ("left", "Does the road curve to the left ahead?"),
    ("right", "Does the road curve to the right ahead?"),
]
CAR_COLORS = [(180, 30, 30), (30, 60, 170), (230, 230, 230), (230, 190, 40), (40, 40, 40), (40, 140, 60)]


def road_x(t: float, cx: float) -> float:
    """Road center at depth t (0 horizon, 1 bottom)."""
    return cx + (S / 2 - cx) * t


def draw(seed: int):
    rng = random.Random(seed)
    im = Image.new("RGB", (S, S), (125 + rng.randint(0, 30), 180 + rng.randint(0, 25), 230))
    d = ImageDraw.Draw(im)
    hz = int(S * HZ)
    d.rectangle([0, hz, S, S], fill=(60 + rng.randint(0, 25), 130 + rng.randint(0, 25), 55))
    curve = rng.choice([-1, 0, 1]) * rng.uniform(0.6, 1.1)
    cx = S / 2 + curve * 260
    half = S * 0.45
    d.polygon([(cx - 30, hz), (cx + 30, hz), (S / 2 + half, S), (S / 2 - half, S)], fill=(62, 62, 66))
    for i in range(10):
        t0, t1 = i / 10 + 0.02, i / 10 + 0.06
        y0, y1 = hz + (S - hz) * t0, hz + (S - hz) * t1
        x0, x1 = road_x(t0, cx), road_x(t1, cx)
        d.polygon([(x0 - 2 - 8 * t0, y0), (x0 + 2 + 8 * t0, y0), (x1 + 2 + 8 * t1, y1), (x1 - 2 - 8 * t1, y1)], fill=(235, 235, 235))
    for _ in range(rng.randint(4, 10)):
        x = rng.choice([rng.randint(10, 230), rng.randint(790, 1010)])
        y = rng.randint(hz - 120, hz)
        d.rectangle([x, y, x + 14, hz + 18], fill=(90, 60, 30))
        d.ellipse([x - 44, y - 80, x + 60, y + 20], fill=(30, 100 + rng.randint(0, 60), 40))
    truth = {"car": False, "person": False, "red": False, "green": False,
             "left": curve < -0.3, "right": curve > 0.3}
    obj = rng.choice(["car", "car", "person", "person", None])
    if obj:
        t = rng.uniform(0.12, 0.85)  # depth: 0.12 far (tiny), 0.85 near
        y = hz + (S - hz) * t
        x = road_x(t, cx) + rng.uniform(-0.25, 0.25) * half * t
        k = t * 2.0  # scale
        if obj == "car":
            col = rng.choice(CAR_COLORS)
            w, h = 150 * k, 90 * k
            d.rectangle([x - w / 2, y - h, x + w / 2, y], fill=col)
            d.rectangle([x - w * 0.35, y - h * 1.35, x + w * 0.35, y - h * 0.95], fill=tuple(int(c * 0.8) for c in col))
            d.rectangle([x - w * 0.45, y - h * 0.25, x - w * 0.3, y - h * 0.1], fill=(255, 220, 60))
            d.rectangle([x + w * 0.3, y - h * 0.25, x + w * 0.45, y - h * 0.1], fill=(255, 220, 60))
            truth["car_color"] = col
        else:
            h = 130 * k
            d.ellipse([x - h * 0.1, y - h, x + h * 0.1, y - h * 0.82], fill=(225, 185, 150))
            d.rectangle([x - h * 0.12, y - h * 0.82, x + h * 0.12, y - h * 0.4], fill=rng.choice(CAR_COLORS))
            d.rectangle([x - h * 0.1, y - h * 0.4, x - h * 0.02, y], fill=(40, 40, 40))
            d.rectangle([x + h * 0.02, y - h * 0.4, x + h * 0.1, y], fill=(40, 40, 40))
        truth[obj] = True
        truth["depth"] = round(t, 3)
    light = rng.choice(["red", "green", None])
    if light:
        lx = rng.choice([rng.randint(700, 900), rng.randint(120, 300)])
        sc = rng.uniform(0.6, 1.4)
        d.rectangle([lx, 150 * sc, lx + 26 * sc, hz], fill=(50, 50, 50))
        top = 70 * sc
        d.rectangle([lx - 24 * sc, top, lx + 50 * sc, top + 160 * sc], fill=(20, 20, 20))
        on = {"red": 0, "green": 2}[light]
        lit = [(255, 30, 30), (255, 200, 0), (30, 255, 60)]
        dim = [(60, 0, 0), (60, 50, 0), (0, 60, 0)]
        for i in range(3):
            c = lit[i] if i == on else dim[i]
            d.ellipse([lx - 12 * sc, top + (10 + i * 48) * sc, lx + 38 * sc, top + (55 + i * 48) * sc], fill=c)
        truth[light] = True
    return im, truth


def main() -> None:
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
    sizes = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [512, 256]
    for sz in sizes:
        (out / f"img{sz}").mkdir(parents=True, exist_ok=True)
        (out / f"rgb{sz}").mkdir(parents=True, exist_ok=True)
    rows = {sz: [] for sz in sizes}
    truths = []
    for i in range(n):
        name = f"s{i:03d}"
        im, truth = draw(seed * 1000 + i)
        for sz in sizes:
            small = im.resize((sz, sz), Image.Resampling.BOX)
            small.save(out / f"img{sz}" / f"{name}.png")
            (out / f"rgb{sz}" / f"{name}.rgb").write_bytes(small.tobytes())
            for key, q in QUESTIONS:
                rows[sz].append({"id": f"{name}__{key}", "task_type": "noul", "image": f"img{sz}/{name}.png", "question": q})
        truths.append({"scene": name, **{k: v for k, v in truth.items()}})
    for sz in sizes:
        (out / f"noul{sz}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[sz]))
    (out / "truth.jsonl").write_text("".join(json.dumps(t) + "\n" for t in truths))
    print(f"{n} scenes, {len(rows[sizes[0]])} questions per size")


if __name__ == "__main__":
    main()
