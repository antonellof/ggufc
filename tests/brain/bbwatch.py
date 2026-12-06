"""Watches a robot run from the host: every event and text slot of the blackboard, the
body's position, and the serial consoles of the images, each stamped with the host
time it was seen. One JSON object per line:
    {"t": host s, "src": "bb", "area": "speech", "kind": "heard", "text": ...}
    {"t": ..., "src": "slot", "slot": "intent", "text": ...}
    {"t": ..., "src": "pose", "sim_t": s, "x": m, "y": m, "yaw": rad, "scene": {name: [x, y]}}  (10 per second)
    {"t": ..., "src": "console", "name": "brain", "line": ...}
    python bbwatch.py BB_FILE OUT.jsonl STOP_FILE NAME=CONSOLE_FILE ...
Stops when STOP_FILE exists (the body's summary) plus 2 s.
"""
import ctypes
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dog import Pose, Scene, load_bb  # noqa: E402

AREAS = ["speech", "cortex", "vision", "motor", "body"]
KINDS = ["note", "heard", "said", "saw", "did", "memory"]
SLOTS = {0: "heard", 2: "say", 3: "intent"}


class Event(ctypes.Structure):
    _fields_ = [("seq", ctypes.c_uint32), ("kind", ctypes.c_uint32), ("id", ctypes.c_uint64), ("t_us", ctypes.c_uint64),
                ("len", ctypes.c_uint32), ("pad", ctypes.c_uint32), ("text", ctypes.c_char * 240)]


def main():
    bbf, out, stop = sys.argv[1:4]
    consoles = [a.split("=", 1) for a in sys.argv[4:]]
    lib, b = load_bb(os.environ.get("GGUFC_BBLIB", "libbb.so"), bbf)
    lib.bbl_next.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(Event),
                             ctypes.POINTER(ctypes.c_ulonglong)]
    lib.bbl_count.restype = ctypes.c_ulonglong
    lib.bbl_count.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cur = [ctypes.c_ulonglong(0) for _ in AREAS]
    lost = ctypes.c_ulonglong(0)
    ev, pose, scene = Event(), Pose(), Scene()
    seen = {s: 0 for s in SLOTS}
    buf = ctypes.create_string_buffer(1024)
    cnt = ctypes.c_ulonglong(0)
    pos = {n: 0 for n, _ in consoles}
    part = {n: "" for n, _ in consoles}
    f = open(out, "w")
    last_pose, t_stop = 0.0, None
    while True:
        now = time.time()
        for i, a in enumerate(AREAS):
            while lib.bbl_next(b, i, ctypes.byref(cur[i]), ctypes.byref(ev), ctypes.byref(lost)):
                f.write(json.dumps({"t": now, "src": "bb", "area": a, "kind": KINDS[ev.kind] if ev.kind < len(KINDS) else ev.kind,
                                    "text": ev.text[: ev.len].decode(errors="replace")}) + "\n")
        for s, name in SLOTS.items():
            c = lib.bbl_count(b, s)
            if c != seen[s]:
                seen[s] = c
                n = lib.bbl_get(b, s, buf, 1023, ctypes.byref(cnt))
                f.write(json.dumps({"t": now, "src": "slot", "slot": name, "text": buf.raw[: max(n, 0)].decode(errors="replace")}) + "\n")
        if now - last_pose >= 0.1 and lib.bbl_get(b, 7, ctypes.byref(pose), ctypes.sizeof(pose), ctypes.byref(cnt)) == ctypes.sizeof(pose):
            last_pose = now
            w, x, y, z = pose.quat
            rec = {"t": now, "src": "pose", "sim_t": pose.t, "x": pose.pos[0], "y": pose.pos[1],
                   "yaw": math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))}
            if lib.bbl_get(b, 4, ctypes.byref(scene), ctypes.sizeof(scene), ctypes.byref(cnt)) == ctypes.sizeof(scene):
                rec["scene"] = {o.name.decode(): [o.x, o.y] for o in scene.obj[: scene.n]}
            f.write(json.dumps(rec) + "\n")
        for n, path in consoles:
            try:
                with open(path, "rb") as cf:
                    cf.seek(pos[n])
                    data = cf.read()
            except FileNotFoundError:
                continue
            if data:
                pos[n] += len(data)
                text = part[n] + data.decode(errors="replace").replace("\r", "")
                *lines, part[n] = text.split("\n")
                for line in lines:
                    f.write(json.dumps({"t": now, "src": "console", "name": n, "line": line}) + "\n")
        f.flush()
        if t_stop is None and os.path.exists(stop):
            t_stop = now
        if t_stop is not None and now - t_stop > 2.0:
            break
        time.sleep(0.01)


if __name__ == "__main__":
    main()
