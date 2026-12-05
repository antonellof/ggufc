#!/usr/bin/env python3
"""Deterministic synthetic road scenes and a small decision set for Vision-Jev parity.

usage: vjev_images.py OUT_DIR    -> OUT_DIR/img/*.png and OUT_DIR/set.jsonl
"""
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

W, H = 512, 512
VERBS = [("go", "keep driving at the current speed"), ("slow", "slow down"),
         ("stop", "brake to a stop"), ("left", "steer left"), ("right", "steer right")]


def scene(seed: int, obstacle: str | None, light: str | None, curve: float) -> Image.Image:
    rng = random.Random(seed)
    im = Image.new("RGB", (W, H), (135, 190, 235))
    d = ImageDraw.Draw(im)
    hz = 220
    d.rectangle([0, hz, W, H], fill=(70, 140, 60))
    cx = W / 2 + curve * 120
    d.polygon([(cx - 18, hz), (cx + 18, hz), (W / 2 + 230, H), (W / 2 - 230, H)], fill=(60, 60, 64))
    for i in range(8):
        t0, t1 = i / 8 + 0.02, i / 8 + 0.07
        y0, y1 = hz + (H - hz) * t0, hz + (H - hz) * t1
        x0 = cx + (W / 2 - cx) * t0
        x1 = cx + (W / 2 - cx) * t1
        d.polygon([(x0 - 1 - 4 * t0, y0), (x0 + 1 + 4 * t0, y0), (x1 + 1 + 4 * t1, y1), (x1 - 1 - 4 * t1, y1)],
                  fill=(240, 240, 240))
    for _ in range(6):
        x = rng.choice([rng.randint(10, 120), rng.randint(390, 500)])
        y = rng.randint(hz - 60, hz)
        d.rectangle([x, y, x + 8, hz + 10], fill=(90, 60, 30))
        d.ellipse([x - 22, y - 40, x + 30, y + 10], fill=(30, 110 + rng.randint(0, 40), 40))
    if obstacle == "car":
        d.rectangle([W / 2 - 70, 330, W / 2 + 70, 420], fill=(180, 30, 30))
        d.rectangle([W / 2 - 50, 300, W / 2 + 50, 335], fill=(150, 25, 25))
        d.rectangle([W / 2 - 60, 400, W / 2 - 40, 412], fill=(255, 220, 60))
        d.rectangle([W / 2 + 40, 400, W / 2 + 60, 412], fill=(255, 220, 60))
    elif obstacle == "person":
        x = W / 2 + 20
        d.ellipse([x - 12, 300, x + 12, 324], fill=(230, 190, 150))
        d.rectangle([x - 14, 324, x + 14, 380], fill=(30, 60, 200))
        d.rectangle([x - 12, 380, x - 2, 420], fill=(40, 40, 40))
        d.rectangle([x + 2, 380, x + 12, 420], fill=(40, 40, 40))
    if light:
        d.rectangle([430, 90, 444, 230], fill=(50, 50, 50))
        d.rectangle([418, 40, 456, 120], fill=(20, 20, 20))
        col = {"red": [(255, 30, 30), (60, 0, 0), (0, 60, 0)],
               "green": [(60, 0, 0), (60, 50, 0), (30, 255, 60)]}[light]
        cols = [col[0], (60, 50, 0) if light == "green" else (60, 50, 0), col[2]]
        for i, c in enumerate(cols):
            d.ellipse([425, 46 + i * 24, 449, 68 + i * 24], fill=c)
    return im


def main() -> None:
    out = Path(sys.argv[1])
    (out / "img").mkdir(parents=True, exist_ok=True)
    cases = [("clear", None, None, 0.0), ("car", "car", None, 0.0), ("person", "person", None, 0.0),
             ("red", None, "red", 0.0), ("green", None, "green", 0.0), ("curve_l", None, None, -1.0),
             ("curve_r", None, None, 1.0), ("car_curve", "car", None, 0.6)]
    rows = []
    for i, (name, obs, light, curve) in enumerate(cases):
        p = f"img/{name}.png"
        scene(100 + i, obs, light, curve).save(out / p)
        opts = [{"id": v, "text": t} for v, t in VERBS]
        rows.append({"id": f"{name}_act", "task_type": "drive", "image": p,
                     "state_text": "speed 40 km/h, lane centered",
                     "question": "You are driving this car. What should the car do next?",
                     "options": opts})
        rows.append({"id": f"{name}_safe", "task_type": "noul", "image": p,
                     "question": "Is the road ahead clear to keep driving?"})
    rows.append({"id": "text_only", "task_type": "drive", "state_text": "speed 40 km/h, obstacle 10 m ahead in lane",
                 "question": "What should the car do next?", "options": [{"id": v, "text": t} for v, t in VERBS]})
    (out / "set.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "samples")


if __name__ == "__main__":
    main()
