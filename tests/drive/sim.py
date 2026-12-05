#!/usr/bin/env python3
"""Driving simulator for a decision build (convert --decide): drives the car of world.py
with the generated two-tick runtime (runtime/decide/drive.c), hosted or as the kernel
image in QEMU, over the same line protocol, and records the drive.

usage: sim.py (--hosted BIN | --image DIR) --out RUN_DIR [--lockstep N] [--max-s S]
  --hosted BIN   a hosted program of the build (build/model, or build/fs/model to compare
                 with the image); frames go through RUN_DIR/frame.rgb, which it maps
  --image DIR    the generated directory: QEMU boots DIR/build/image/model.img with
                 drive=0xf0000000 on M_CORES + 1 vCPUs; guest RAM is the file
                 RUN_DIR/guest.ram (sparse), where frames are written
  --lockstep N   lockstep (virtual time): every tick waits for its reply and a frame's
                 decision applies N ticks after the frame; the drive depends only on the
                 model's answers (recorded drives). Default: real time at 20 Hz, the car
                 never waits (a reply that misses its tick is counted late)
Output: RUN_DIR/log.jsonl (one record per tick, per console line, per event) and
RUN_DIR/frames.npz (every frame sent to the model, by tick).
"""
import argparse
import json
import mmap
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import world as W  # noqa: E402

RAM_BASE, FRAME_ADDR = 0x40000000, 0xF0000000


def stop_line_mm(w):
    """The map: distance from the car's front to the next stop line ahead, -1 if none
    within 100 m."""
    for ls in (W.LIGHT1_S, W.LIGHT2_S):
        d = ls - w.s - 2.1
        if d > -0.5:
            return int(round(d * 1000)) if d <= 100 else -1
    return -1


class Link:
    """The car's console: a process whose stdin / stdout carry the protocol, and the frame
    buffer it reads."""

    def __init__(self, a, out):
        self.t0 = time.monotonic()
        self.q = queue.Queue()
        if a.hosted:
            size = 0
            self.path = out / "frame.rgb"
            self.mode = "hosted"
            cmd = [a.hosted, "-J", str(self.path)]
            self.offset = 0
        else:
            d = Path(a.image)
            cores = int(re.search(r"#define M_CORES (\d+)", (d / "model.h").read_text()).group(1))
            self.path = out / "guest.ram"
            self.mode = "image"
            size = 3 << 30
            self.offset = FRAME_ADDR - RAM_BASE
            cmd = ["qemu-system-aarch64", "-M", "virt,memory-backend=ram0", "-object", f"memory-backend-file,id=ram0,size=3G,mem-path={self.path},share=on",
                   "-accel", a.accel, "-cpu", "host", "-smp", str(cores + 1), "-m", "3G", "-display", "none", "-serial", "stdio",
                   "-monitor", "none", "-no-reboot", "-kernel", str(d / "build/image/model.img"), "-append", f"drive={FRAME_ADDR:#x} shutdown=1"]
        self.size = size
        self.cmd = cmd

    def start(self, frame_bytes):
        size = self.size or frame_bytes
        with open(self.path, "wb") as f:
            f.truncate(size)
        self.fd = os.open(self.path, os.O_RDWR)
        self.mm = mmap.mmap(self.fd, size)
        self.t0 = time.monotonic()
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        buf = b""
        while True:
            c = self.p.stdout.read(4096)
            if not c:
                self.q.put((time.monotonic() - self.t0, None))
                return
            buf += c
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.q.put((time.monotonic() - self.t0, line.decode("utf-8", "replace").rstrip("\r")))

    def now(self):
        return time.monotonic() - self.t0

    def send(self, s):
        self.p.stdin.write((s + "\n").encode())

    def frame(self, rgb):
        self.mm[self.offset:self.offset + len(rgb)] = rgb

    def close(self):
        try:
            self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.mm.close()
        os.close(self.fd)
        if self.mode == "image":
            self.path.unlink()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hosted")
    g.add_argument("--image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lockstep", type=int, default=0)
    ap.add_argument("--max-s", type=float, default=150.0, help="simulated seconds at most")
    ap.add_argument("--accel", default="hvf")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")

    def rec(**kw):
        log.write(json.dumps(kw) + "\n")

    link = Link(a, out)
    w = W.World()
    frames = {}
    lines = []

    def take(block_until=None, want_v=None):
        """Console lines until the reply V <want_v> (or the deadline); returns it or None."""
        while True:
            timeout = None if block_until is None else max(0.0, block_until - link.now())
            try:
                t, line = link.q.get(timeout=timeout)
            except queue.Empty:
                return None
            if line is None:
                if want_v == 1 << 30:  # the drive is over: the program ended
                    return None
                raise SystemExit(f"the car's console closed ({link.mode})")
            rec(k="line", t=round(t, 6), s=line)
            lines.append(line)
            if want_v is not None and line.startswith("V "):
                f = line.split()
                if int(f[1]) >= want_v:
                    return f
            if want_v is None and line.startswith("READY"):
                return line.split()

    size = None
    link.start(256 * 256 * 3)
    ready = take(block_until=link.now() + 300)
    if not ready:
        raise SystemExit("no READY from the car")
    size = int(ready[1])
    ready_s = round(link.now(), 3)
    rec(k="meta", mode=link.mode, cmd=link.cmd, lockstep=a.lockstep, frame=size, ready_s=ready_s, dt=W.DT, speeds=W.SPEED)
    if size * size * 3 != 256 * 256 * 3 and link.mode == "hosted":
        raise SystemExit("the hosted frame file is sized for 256x256")
    if a.lockstep:
        link.send(f"L {a.lockstep}")
    verb, steer, want = "STOP", 0, False
    late = 0
    stuck_s, best_s, end_ticks = 0.0, 0.0, None
    t_start = link.now()
    nxt = t_start
    while w.tick < int(a.max_s / W.DT):
        sp, off, head = w.sensors()
        stop = stop_line_mm(w)
        flag = ""
        if want:
            img = W.front_camera(w, size)
            rgb = img.tobytes()
            link.frame(rgb)
            frames[w.tick] = np.frombuffer(rgb, dtype=np.uint8).reshape(size, size, 3)
            flag = " F"
        t_send = link.now()
        link.send(f"T {w.tick} {sp} {off} {head} {stop}{flag}")
        deadline = None if a.lockstep else nxt + W.DT
        v = take(block_until=deadline, want_v=w.tick)
        if v is None:
            late += 1
            got = False
        else:
            verb, steer, want = v[2], int(v[3]), v[4] == "R"
            got = True
        rec(k="tick", tick=w.tick, t=round(t_send, 6), state=w.state(), stop=stop, frame=bool(flag), verb=verb, steer=steer, on_time=got)
        tick_was = w.tick
        n_ev = len(w.events)
        w.step(verb, steer)
        for tk, ev in w.events[n_ev:]:
            rec(k="event", tick=tk, t=round(link.now(), 6), ev=ev)
            print(f"[{tk * W.DT:6.2f} s] {ev}", file=sys.stderr)
        # the end: past the last light and 30 m on, crashed (2 s later), or stuck 30 s
        if w.s > best_s + 0.5:
            best_s, stuck_s = w.s, 0.0
        else:
            stuck_s += W.DT
        if end_ticks is None and (w.s > W.LIGHT2_S + 30 or w.crashed or stuck_s > 30):
            end_ticks = tick_was + (40 if w.crashed else 1)
        if end_ticks is not None and w.tick >= end_ticks:
            break
        if not a.lockstep:
            nxt += W.DT
            pause = nxt - link.now()
            if pause > 0:
                time.sleep(pause)
    link.send("Q")
    while not any(x.startswith("END") for x in lines[-3:]):
        if take(block_until=link.now() + 30, want_v=1 << 30) is None:
            break
    link.close()
    np.savez_compressed(out / "frames.npz", **{f"t{k:06d}": v for k, v in frames.items()})
    dec = [line for line in lines if line.startswith("D ")]
    reflex = [int(line.split()[5]) for line in lines if line.startswith("V ")]
    dus = [int(line.split()[3]) for line in dec]
    summary = {"mode": link.mode, "lockstep": a.lockstep, "ticks": w.tick, "sim_s": round(w.t, 2), "s": round(w.s, 1), "crashed": w.crashed,
               "events": w.events, "late_replies": late,
               "decisions": len(dec), "ready_s": ready_s, "first_decision_ms": dus[0] / 1000 if dus else None}
    for name, xs in (("reflex_us", reflex), ("decision_ms", [x / 1000 for x in dus[1:]])):
        if xs:
            arr = np.array(xs, dtype=np.float64)
            summary[name] = {"p50": float(np.percentile(arr, 50)), "p99": float(np.percentile(arr, 99)), "max": float(arr.max()), "n": len(xs)}
    rec(k="summary", **summary)
    log.close()
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
