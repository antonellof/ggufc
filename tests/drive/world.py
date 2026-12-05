"""The driving simulator's world: a road with curves, two traffic lights, a person and a
stopped car on the road, trees; the car's kinematics; a small software renderer (flat
shaded polygons in painter's order, own geometry, no assets).

Deterministic: the same commands give the same states and the same frames, byte for
byte (the recorded drives compare the image with the hosted build on them).

Coordinates: x east, y north, z up, metres; yaw counter clockwise from +x. The road is a
centerline sampled every DS metres (arc length s) with a lateral coordinate d (left +).
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw

DS = 0.5
ROAD_HALF = 3.5
DT = 0.05  # 20 Hz
WHEELBASE = 2.7
SPEED = {"GO": 6.0, "SLOW": 3.5, "STOP": 0.0}
ACCEL, BRAKE = 1.5, 4.0  # m/s^2
STEER_MAX = 0.5  # rad
STEER_RATE = 1.0  # rad/s

# (kind, length) straight, (kind, radius, degrees: + left)
TRACK = [("S", 70), ("C", 45, 50), ("S", 60), ("C", 45, -60), ("S", 80), ("C", 60, 40), ("S", 90)]
LIGHT1_S, PERSON_S, CAR_S, LIGHT2_S = 60.0, 160.0, 262.0, 360.0


def build_track():
    xs, ys, yaws = [0.0], [0.0], [math.pi / 2]
    for seg in TRACK:
        if seg[0] == "S":
            n, dyaw = int(round(seg[1] / DS)), 0.0
        else:
            ang = math.radians(seg[2])
            n = int(round(abs(ang) * seg[1] / DS))
            dyaw = ang / n
        for _ in range(n):
            yaw = yaws[-1] + dyaw / 2
            xs.append(xs[-1] + DS * math.cos(yaw))
            ys.append(ys[-1] + DS * math.sin(yaw))
            yaws.append(yaws[-1] + dyaw)
    return np.array(xs), np.array(ys), np.array(yaws)


TX, TY, TYAW = build_track()
S_END = (len(TX) - 1) * DS


def at(s, d=0.0):
    """World (x, y, yaw) of road coordinates (s, d)."""
    s = min(max(s, 0.0), S_END)
    i = min(int(s / DS), len(TX) - 2)
    f = s / DS - i
    x = TX[i] + (TX[i + 1] - TX[i]) * f
    y = TY[i] + (TY[i + 1] - TY[i]) * f
    yaw = TYAW[i] + (TYAW[i + 1] - TYAW[i]) * f
    return x - d * math.sin(yaw), y + d * math.cos(yaw), yaw


def project_road(x, y, i0):
    """Nearest centerline sample around index i0: (s, d, road yaw, index)."""
    lo, hi = max(0, i0 - 40), min(len(TX), i0 + 40)
    dx, dy = TX[lo:hi] - x, TY[lo:hi] - y
    i = lo + int(np.argmin(dx * dx + dy * dy))
    yaw = TYAW[i]
    tx, ty = math.cos(yaw), math.sin(yaw)
    rx, ry = x - TX[i], y - TY[i]
    return i * DS + rx * tx + ry * ty, -rx * ty + ry * tx, yaw, i


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class World:
    """The scene and the car. step() advances one 20 Hz tick under a command."""

    def __init__(self, seed=7):
        self.t = 0.0
        self.tick = 0
        x, y, yaw = at(0.0)
        self.car = {"x": x, "y": y, "yaw": yaw, "v": 0.0, "steer": 0.0}
        self.idx = 0
        self.s, self.d, self.head = 0.0, 0.0, 0.0
        self.light1 = "red"  # turns green after the car waited 3 s within 30 m of its stop line
        self.person = {"s": PERSON_S, "d": 0.6, "walk": None}  # walks off the road after the car waited
        self.other = {"s": CAR_S, "v": 0.0, "go": None}  # stopped car, drives off once the car waits behind it
        self.wait = 0.0  # seconds stopped
        self.events = []
        self.crashed = False
        rng = random.Random(seed)
        self.trees = []
        s = 5.0
        while s < S_END + 40:
            side = rng.choice([-1, 1])
            d = side * rng.uniform(ROAD_HALF + 4.0, ROAD_HALF + 18.0)
            if abs(s - LIGHT1_S) > 6 and abs(s - LIGHT2_S) > 6:
                x, y, _ = at(min(s, S_END), d)
                if s > S_END:  # beyond the end: straight on
                    x, y, _ = at(S_END, d)
                    yaw = TYAW[-1]
                    x, y = x + (s - S_END) * math.cos(yaw), y + (s - S_END) * math.sin(yaw)
                self.trees.append((x, y, rng.uniform(1.6, 2.6), rng.uniform(2.5, 4.0), rng.randint(0, 2)))
            s += rng.uniform(4.0, 11.0)

    def light(self, which):
        return self.light1 if which == 1 else "green"

    def step(self, verb, steer_mrad):
        c = self.car
        target = SPEED.get(verb, 0.0)
        if c["v"] < target:
            c["v"] = min(target, c["v"] + ACCEL * DT)
        else:
            c["v"] = max(target, c["v"] - BRAKE * DT)
        want = max(-STEER_MAX, min(STEER_MAX, steer_mrad / 1000.0))
        c["steer"] += max(-STEER_RATE * DT, min(STEER_RATE * DT, want - c["steer"]))
        if not self.crashed:
            c["yaw"] = wrap(c["yaw"] + c["v"] / WHEELBASE * math.tan(c["steer"]) * DT)
            c["x"] += c["v"] * math.cos(c["yaw"]) * DT
            c["y"] += c["v"] * math.sin(c["yaw"]) * DT
        self.t += DT
        self.tick += 1
        self.s, self.d, ryaw, self.idx = project_road(c["x"], c["y"], self.idx)
        self.head = wrap(c["yaw"] - ryaw)
        self.wait = self.wait + DT if c["v"] < 0.05 else 0.0
        # the scene reacts
        if self.light1 == "red" and 0 < LIGHT1_S - self.s < 30 and self.wait > 3.0:
            self.light1 = "green"
            self.events.append((self.tick, "light 1 green"))
        p = self.person
        if p["walk"] is None and 0 < PERSON_S - self.s < 40 and self.wait > 1.5:
            p["walk"] = self.t
            self.events.append((self.tick, "person walks off"))
        if p["walk"] is not None and p["d"] < ROAD_HALF + 4.0:
            p["d"] += 1.4 * DT
        o = self.other
        if o["go"] is None and 0 < CAR_S - self.s < 60 and self.wait > 1.5:
            o["go"] = self.t
            self.events.append((self.tick, "car ahead drives off"))
        if o["go"] is not None:
            o["v"] = min(12.0, o["v"] + 2.5 * DT)
            o["s"] += o["v"] * DT
        # collisions and rule breaking
        if not self.crashed:
            if p["d"] < 1.5 and abs(self.s - (PERSON_S - 0.0)) < 2.6 and abs(self.d - p["d"]) < 1.4:
                self.crash("hit the person")
            if abs(self.s - o["s"]) < 4.3 and o["s"] < S_END:
                self.crash("hit the car ahead")
            if self.light1 == "red" and self.s > LIGHT1_S and self.s - c["v"] * DT <= LIGHT1_S:
                self.events.append((self.tick, "ran the red light"))
        return self

    def crash(self, why):
        self.crashed = True
        self.car["v"] = 0.0
        self.events.append((self.tick, why))

    def sensors(self):
        """The T line's numbers: speed mm/s, lane offset mm, heading error mrad."""
        return int(round(self.car["v"] * 1000)), int(round(self.d * 1000)), int(round(self.head * 1000))

    def state(self):
        c = self.car
        return {"t": round(self.t, 3), "x": c["x"], "y": c["y"], "yaw": c["yaw"], "v": c["v"], "steer": c["steer"], "s": self.s, "d": self.d,
                "light1": self.light1, "person_d": self.person["d"], "other_s": self.other["s"], "crashed": self.crashed}

    @staticmethod
    def from_state(st, base):
        """A copy of base (the static scene) at a recorded state, for the video."""
        w = base
        w.car = {"x": st["x"], "y": st["y"], "yaw": st["yaw"], "v": st["v"], "steer": st["steer"]}
        w.s, w.d, w.light1 = st["s"], st["d"], st["light1"]
        w.person = dict(w.person, d=st["person_d"])
        w.other = dict(w.other, s=st["other_s"])
        w.crashed = st["crashed"]
        return w


# ---------------------------------------------------------------- renderer

SKY, SKY2 = (135, 190, 235), (190, 220, 245)
GRASS = (78, 140, 62)
ROAD = (62, 62, 66)
PAINT = (235, 235, 235)


class Camera:
    def __init__(self, pos, yaw, pitch, w, h, fov_deg):
        self.c = np.array(pos, dtype=np.float64)
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        self.f = np.array([cy * cp, sy * cp, -sp])
        self.r = np.array([sy, -cy, 0.0])
        self.u = np.cross(self.r, self.f)
        self.w, self.h = w, h
        self.fp = w / 2 / math.tan(math.radians(fov_deg) / 2)
        self.near = 0.3

    def cam(self, pts):
        rel = np.asarray(pts, dtype=np.float64) - self.c
        return np.stack([rel @ self.r, rel @ self.u, rel @ self.f], axis=-1)

    def poly(self, pts):
        """Camera space polygon clipped at the near plane -> screen points or None."""
        q = self.cam(pts)
        out = []
        n = len(q)
        for i in range(n):
            a, b = q[i], q[(i + 1) % n]
            ain, bin_ = a[2] >= self.near, b[2] >= self.near
            if ain:
                out.append(a)
            if ain != bin_:
                t = (self.near - a[2]) / (b[2] - a[2])
                out.append(a + (b - a) * t)
        if len(out) < 3:
            return None
        o = np.array(out)
        return [(self.w / 2 + self.fp * x / z, self.h / 2 - self.fp * y / z) for x, y, z in o]

    def depth(self, p):
        return float((np.asarray(p) - self.c) @ self.f)


def shade(col, k):
    return tuple(max(0, min(255, int(v * k))) for v in col)


def box(cx, cy, yaw, length, width, z0, z1):
    """8 corners and 6 faces (outward normals) of an oriented box."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for z in (z0, z1):
        for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            pts.append((cx + a * length / 2 * c - b * width / 2 * s, cy + a * length / 2 * s + b * width / 2 * c, z))
    faces = [((0, 1, 2, 3), (0, 0, -1), 0.5), ((4, 5, 6, 7), (0, 0, 1), 1.0),
             ((0, 1, 5, 4), (c, s, 0), 0.8), ((2, 3, 7, 6), (-c, -s, 0), 0.72),
             ((1, 2, 6, 5), (s, -c, 0), 0.62), ((3, 0, 4, 7), (-s, c, 0), 0.9)]
    return pts, faces


class Scene:
    """Primitives of the world for one camera, drawn far to near."""

    def __init__(self, cam):
        self.cam = cam
        self.items = []  # (depth, kind, data)

    def add_box(self, col, *args, depth_bias=0.0):
        pts, faces = box(*args)
        cam = self.cam
        for idx, n, k in faces:
            fc = np.mean([pts[i] for i in idx], axis=0)
            if np.dot(n, cam.c - fc) <= 0:
                continue
            sp = cam.poly([pts[i] for i in idx])
            if sp:
                self.items.append((cam.depth(fc) + depth_bias, "poly", (sp, shade(col, k))))

    def add_ball(self, col, center, radius, depth_bias=0.0):
        q = self.cam.cam([center])[0]
        if q[2] < self.cam.near + radius:
            return
        x, y = self.cam.w / 2 + self.cam.fp * q[0] / q[2], self.cam.h / 2 - self.cam.fp * q[1] / q[2]
        r = self.cam.fp * radius / q[2]
        self.items.append((q[2] + depth_bias, "ell", ((x - r, y - r, x + r, y + r), col)))

    def draw(self, img):
        d = ImageDraw.Draw(img)
        for _, kind, (geo, col) in sorted(self.items, key=lambda it: -it[0]):
            if kind == "poly":
                d.polygon(geo, fill=col)
            else:
                d.ellipse(geo, fill=col)


CAR_COLS = [(190, 40, 35), (40, 70, 170), (225, 225, 225)]


def add_car(sc, x, y, yaw, col):
    sc.add_box(col, x, y, yaw, 4.2, 1.8, 0.25, 1.15)
    c, s = math.cos(yaw), math.sin(yaw)
    sc.add_box(shade(col, 0.85), x - 0.3 * c, y - 0.3 * s, yaw, 2.3, 1.6, 1.15, 1.7)
    # tail lights and wheels
    for b in (0.65, -0.65):
        tx, ty = x - 2.11 * c - b * s, y - 2.11 * s + b * c
        sc.add_box((255, 210, 60), tx, ty, yaw, 0.04, 0.35, 0.75, 0.95, depth_bias=-0.05)
    for a in (1.35, -1.35):
        for b in (0.92, -0.92):
            sc.add_box((25, 25, 25), x + a * c - b * s, y + a * s + b * c, yaw, 0.7, 0.25, 0.0, 0.62)


def add_person(sc, x, y, yaw, shirt):
    c, s = math.cos(yaw), math.sin(yaw)
    for b in (0.11, -0.11):
        sc.add_box((40, 40, 45), x - b * s, y + b * c, yaw, 0.18, 0.16, 0.0, 0.85)
    sc.add_box(shirt, x, y, yaw, 0.26, 0.5, 0.85, 1.45)
    sc.add_ball((225, 185, 150), (x, y, 1.6), 0.15)


def add_light(sc, s_pos, state):
    x, y, yaw = at(s_pos, -(ROAD_HALF + 0.8))
    sc.add_box((55, 55, 55), x, y, yaw, 0.18, 0.18, 0.0, 4.2)
    hx, hy, _ = at(s_pos, -(ROAD_HALF - 0.2))
    sc.add_box((55, 55, 55), (x + hx) / 2, (y + hy) / 2, yaw + math.pi / 2, 1.0, 0.12, 4.1, 4.25)
    sc.add_box((20, 20, 20), hx, hy, yaw, 0.35, 0.65, 2.6, 4.4)
    lit = {"red": 0, "green": 2}[state]
    for i, (on, off) in enumerate((((255, 35, 30), (70, 10, 10)), ((255, 200, 0), (70, 55, 0)), ((40, 255, 70), (0, 65, 10)))):
        cz = 4.05 - i * 0.58
        sc.add_ball(on if i == lit else off, (hx - 0.2 * math.cos(yaw), hy - 0.2 * math.sin(yaw), cz), 0.23, depth_bias=-0.3)


def render(world, cam, ego=False):
    """The world from cam as an RGB image (cam.w x cam.h)."""
    w, h = cam.w, cam.h
    img = Image.new("RGB", (w, h), SKY)
    d = ImageDraw.Draw(img)
    # sky gradient and ground below the horizon
    hy = h / 2 - cam.fp * (-cam.f[2]) / math.hypot(cam.f[0], cam.f[1])
    for i in range(8):
        y0 = int(hy * i / 8)
        d.rectangle([0, y0, w, int(hy * (i + 1) / 8)], fill=tuple(int(a + (b - a) * i / 7) for a, b in zip(SKY, SKY2)))
    d.rectangle([0, int(hy), w, h], fill=GRASS)
    # road strips: from behind the camera to 160 m ahead
    s0 = max(0.0, world.s - 12.0)
    s1 = min(S_END, world.s + 160.0)
    s = s0
    while s < s1:
        step = 1.0 if s - world.s < 40 else 2.5
        e = min(s1, s + step)
        poly = [(*at(s, ROAD_HALF)[:2], 0), (*at(e, ROAD_HALF)[:2], 0), (*at(e, -ROAD_HALF)[:2], 0), (*at(s, -ROAD_HALF)[:2], 0)]
        sp = cam.poly(poly)
        if sp:
            d.polygon(sp, fill=ROAD)
        s = e
    if s1 >= S_END:  # the road goes on straight past the track's end
        x0, y0, yaw = at(S_END)
        c, sn = math.cos(yaw), math.sin(yaw)
        far = 300.0
        poly = [(x0 - ROAD_HALF * sn, y0 + ROAD_HALF * c, 0), (x0 - ROAD_HALF * sn + far * c, y0 + ROAD_HALF * c + far * sn, 0),
                (x0 + ROAD_HALF * sn + far * c, y0 - ROAD_HALF * c + far * sn, 0), (x0 + ROAD_HALF * sn, y0 - ROAD_HALF * c, 0)]
        sp = cam.poly(poly)
        if sp:
            d.polygon(sp, fill=ROAD)
    # center dashes and stop lines
    s = math.floor(s0 / 9.0) * 9.0
    while s < s1:
        a, b = max(s, 0.0), min(s + 3.0, S_END)
        if b > a:
            sp = cam.poly([(*at(a, 0.09)[:2], 0.01), (*at(b, 0.09)[:2], 0.01), (*at(b, -0.09)[:2], 0.01), (*at(a, -0.09)[:2], 0.01)])
            if sp:
                d.polygon(sp, fill=PAINT)
        s += 9.0
    for ls in (LIGHT1_S, LIGHT2_S):
        sp = cam.poly([(*at(ls - 0.4, 0.2)[:2], 0.01), (*at(ls, 0.2)[:2], 0.01), (*at(ls, -ROAD_HALF)[:2], 0.01), (*at(ls - 0.4, -ROAD_HALF)[:2], 0.01)])
        if sp:
            d.polygon(sp, fill=PAINT)
    # objects
    sc = Scene(cam)
    for x, y, r, trunk, kind in world.trees:
        if cam.depth((x, y, 0)) < -5 or cam.depth((x, y, 0)) > 170:
            continue
        sc.add_box((95, 65, 35), x, y, 0.0, 0.4, 0.4, 0.0, trunk + 0.5)
        green = ((40, 110, 45), (55, 130, 50), (35, 95, 40))[kind]
        sc.add_ball(green, (x, y, trunk + r * 0.8), r)
    add_light(sc, LIGHT1_S, world.light1)
    add_light(sc, LIGHT2_S, "green")
    p = world.person
    px, py, pyaw = at(p["s"], p["d"])
    add_person(sc, px, py, pyaw + math.pi, (230, 190, 40))
    o = world.other
    if o["s"] < S_END + 200:
        ox, oy, oyaw = at(min(o["s"], S_END))
        if o["s"] > S_END:
            ox, oy = ox + (o["s"] - S_END) * math.cos(oyaw), oy + (o["s"] - S_END) * math.sin(oyaw)
        add_car(sc, ox, oy, oyaw, CAR_COLS[0])
    if ego:
        c = world.car
        add_car(sc, c["x"], c["y"], c["yaw"], (235, 235, 240))
    sc.draw(img)
    return img


def front_camera(world, size, oversample=3):
    """The model's camera: 1.4 m up, pitched 5 degrees down, 60 degree field of view;
    drawn at oversample x size and box filtered (antialiased)."""
    c = world.car
    n = size * oversample
    cam = Camera((c["x"] + 1.0 * math.cos(c["yaw"]), c["y"] + 1.0 * math.sin(c["yaw"]), 1.4), c["yaw"], math.radians(5.0), n, n, 60.0)
    img = render(world, cam)
    return img.resize((size, size), Image.Resampling.BOX)


def chase_camera(world, w, h):
    c = world.car
    yaw = c["yaw"]
    cam = Camera((c["x"] - 9.0 * math.cos(yaw), c["y"] - 9.0 * math.sin(yaw), 4.2), yaw, math.radians(14.0), w * 2, h * 2, 70.0)
    return render(world, cam, ego=True).resize((w, h), Image.Resampling.LANCZOS)
