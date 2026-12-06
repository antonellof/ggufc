"""The robot dog's body: a Unitree Go2 (MuJoCo Menagerie) in a small room, simulated with
MuJoCo and connected to the brain through the blackboard (runtime/platform/bb.h).

Every 20 ms control step the body writes its state (BB_POSE) and applies the motor area's
joint targets (BB_MOTION) with a PD loop at the physics rate, as the robot's motor drivers
do. Ten times a second it renders its head camera into BB_FRAME (RGB, FRAME x FRAME).
With --lockstep it waits for the motion answering each pose, so a run depends on the
programs only, not on timing; without it, it runs in real time on the latest motion.

    python dog.py BB_FILE --seconds 10 [--lockstep] [--video out.mp4] [--json out.json]
Needs: pip install mujoco; MuJoCo Menagerie (--menagerie DIR, default $GGUFC_MENAGERIE).
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FRAME = 256          # head camera frame size (the vision area's input)
CONTROL_DT = 0.02    # 50 Hz control
FRAME_EVERY = 5      # control steps per camera frame (10 Hz)
BB_MOTOR, BB_BODY = 3, 4
BB_HEARD, BB_SAY, BB_INTENT, BB_SCENE = 0, 2, 3, 4
BB_MOTION, BB_POSE, BB_FRAME = 6, 7, 8
BB_SCENE_SIM = 1
BB_EV_NOTE, BB_EV_SAW, BB_EV_DID = 0, 3, 4


class Pose(ctypes.Structure):
    _fields_ = [("step", ctypes.c_uint64), ("t", ctypes.c_double), ("pos", ctypes.c_float * 3), ("quat", ctypes.c_float * 4),
                ("vel", ctypes.c_float * 3), ("gyro", ctypes.c_float * 3), ("q", ctypes.c_float * 12), ("dq", ctypes.c_float * 12),
                ("contact", ctypes.c_float * 4), ("fallen", ctypes.c_uint32), ("pad", ctypes.c_uint32)]


class Motion(ctypes.Structure):
    _fields_ = [("for_step", ctypes.c_uint64), ("q", ctypes.c_float * 12), ("kp", ctypes.c_float * 12),
                ("kd", ctypes.c_float * 12), ("tau", ctypes.c_float * 12)]


class Obj(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 16), ("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("pad", ctypes.c_float)]


class Scene(ctypes.Structure):
    _fields_ = [("step", ctypes.c_uint64), ("n", ctypes.c_uint32), ("source", ctypes.c_uint32), ("obj", Obj * 8)]


def load_bb(lib_path, bb_path):
    lib = ctypes.CDLL(lib_path)
    lib.bbl_open.restype = ctypes.c_void_p
    lib.bbl_open.argtypes = [ctypes.c_char_p]
    lib.bbl_put.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_ulonglong]
    lib.bbl_get.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_ulonglong)]
    lib.bbl_emit.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint, ctypes.c_ulonglong]
    b = lib.bbl_open(bb_path.encode())
    if not b:
        sys.exit(f"dog.py: no blackboard in {bb_path} (create it with bbhost init)")
    return lib, b


def build(menagerie):
    """the Go2 scene plus a room, toys, a person and the head camera"""
    spec = mujoco.MjSpec.from_file(os.path.join(menagerie, "unitree_go2", "scene.xml"))
    w = spec.worldbody
    G = mujoco.mjtGeom
    for name, pos, size in [("wall_n", [2.0, 3.0, 0.35], [5.0, 0.05, 0.35]), ("wall_s", [2.0, -3.0, 0.35], [5.0, 0.05, 0.35]),
                            ("wall_e", [7.0, 0.0, 0.35], [0.05, 3.0, 0.35]), ("wall_w", [-3.0, 0.0, 0.35], [0.05, 3.0, 0.35])]:
        w.add_geom(name=name, type=G.mjGEOM_BOX, pos=pos, size=size, rgba=[0.82, 0.78, 0.70, 1])
    ball = w.add_body(name="ball", pos=[2.5, 0.6, 0.11])
    ball.add_freejoint()
    ball.add_geom(name="ball", type=G.mjGEOM_SPHERE, size=[0.11, 0, 0], rgba=[0.9, 0.12, 0.1, 1], mass=0.25)
    box = w.add_body(name="box", pos=[4.0, -1.4, 0.15])
    box.add_freejoint()
    box.add_geom(name="box", type=G.mjGEOM_BOX, size=[0.15, 0.15, 0.15], rgba=[0.15, 0.3, 0.85, 1], mass=1.5)
    person = w.add_body(name="person", pos=[5.5, 1.2, 0])
    person.add_geom(name="legs", type=G.mjGEOM_CAPSULE, fromto=[0, 0, 0.05, 0, 0, 0.85], size=[0.12, 0, 0], rgba=[0.2, 0.2, 0.3, 1])
    person.add_geom(name="torso", type=G.mjGEOM_CAPSULE, fromto=[0, 0, 0.9, 0, 0, 1.4], size=[0.18, 0, 0], rgba=[0.95, 0.75, 0.1, 1])
    person.add_geom(name="head", type=G.mjGEOM_SPHERE, pos=[0, 0, 1.68], size=[0.12, 0, 0], rgba=[0.88, 0.7, 0.55, 1])
    # head camera on the front of the base, looking forward and a little down
    spec.body("base").add_camera(name="head", pos=[0.30, 0, 0.06], xyaxes=[0, -1, 0, 0.17, 0, 0.98], fovy=75)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    return spec.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bb")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--lockstep", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--video-size", default="720x480", help="WxH of the tracking view (the head camera goes beside it)")
    ap.add_argument("--json")
    ap.add_argument("--intents", default="", help="T:INTENT,... write INTENT at simulated time T (a stand-in for the brain)")
    ap.add_argument("--heard", default="", help="T:TEXT|T:TEXT... write TEXT as heard at simulated time T (a stand-in for the ears)")
    ap.add_argument("--menagerie", default=os.environ.get("GGUFC_MENAGERIE", ""))
    ap.add_argument("--lib", default=os.environ.get("GGUFC_BBLIB", "libbb.so"))
    a = ap.parse_args()
    if not a.menagerie:
        sys.exit("dog.py: give --menagerie DIR (a clone of github.com/google-deepmind/mujoco_menagerie)")
    lib, b = load_bb(a.lib, a.bb)
    m = build(a.menagerie)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    sub = int(round(CONTROL_DT / m.opt.timestep))
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("FL", "FR", "RL", "RR")]
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    eye = mujoco.Renderer(m, FRAME, FRAME)
    video = None
    if a.video:
        vw, vh = (int(v) for v in a.video_size.split("x"))
        view = mujoco.Renderer(m, vh, vw)
        inset = mujoco.Renderer(m, FRAME, FRAME)  # its own: the frames sent to the brain stay the same with or without a video
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = base
        cam.distance, cam.azimuth, cam.elevation = 4.2, -125, -36
        video = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{vw + FRAME}x{vh}",
                                  "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", a.video], stdin=subprocess.PIPE)
    pose, motion, scene = Pose(), Motion(), Scene()
    objs = [(n, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)) for n in ("ball", "box", "person")]
    scene.n, scene.source = len(objs), BB_SCENE_SIM
    for i, (n, _) in enumerate(objs):
        scene.obj[i].name = n.encode()
    intents = sorted([(float(t), BB_INTENT, x) for t, x in (e.split(":", 1) for e in a.intents.split(",") if e)] +
                     [(float(t), BB_HEARD, x) for t, x in (e.split(":", 1) for e in a.heard.split("|") if e)])
    log = []
    cnt = ctypes.c_ulonglong(0)
    h = hashlib.sha256()
    kp = np.zeros(12); kd = np.zeros(12); qt = d.qpos[7:19].copy(); ff = np.zeros(12)
    have_motion = False
    fell = False
    steps = int(round(a.seconds / CONTROL_DT))
    t0 = time.monotonic()
    lib.bbl_emit(b, BB_BODY, BB_EV_NOTE, b"body up", 7, 0)
    contact = np.zeros(4)
    for k in range(steps + 1):
        # state out
        w_, x_, y_, z_ = d.qpos[3:7]
        up = 1 - 2 * (x_ * x_ + y_ * y_)  # z axis of the base, world z component
        fallen = d.qpos[2] < 0.15 or up < 0.5
        if fallen and not fell:
            lib.bbl_emit(b, BB_BODY, BB_EV_NOTE, b"fell", 4, int(d.time * 1e6))
            fell = True
        pose.step, pose.t = k, d.time
        pose.pos[:] = d.qpos[0:3]
        pose.quat[:] = d.qpos[3:7]
        pose.vel[:] = d.qvel[0:3]
        pose.gyro[:] = d.qvel[3:6]
        pose.q[:] = d.qpos[7:19]
        pose.dq[:] = d.qvel[6:18]
        contact[:] = 0
        fr = np.zeros(6)
        for j in range(d.ncon):
            c = d.contact[j]
            for i, f in enumerate(feet):
                if c.geom1 == f or c.geom2 == f:
                    mujoco.mj_contactForce(m, d, j, fr)
                    contact[i] += fr[0]  # normal force, N
        pose.contact[:] = contact
        pose.fallen = int(fallen)
        while intents and d.time >= intents[0][0] - 1e-9:
            t_, slot_, x_ = intents.pop(0)
            lib.bbl_put(b, slot_, x_.encode(), len(x_), int(d.time * 1e6))
            log.append([round(d.time, 2), "intent" if slot_ == BB_INTENT else "heard", x_])
        scene.step = k
        for i, (_, bid) in enumerate(objs):
            scene.obj[i].x, scene.obj[i].y, scene.obj[i].z = d.xpos[bid]
        lib.bbl_put(b, BB_SCENE, ctypes.byref(scene), ctypes.sizeof(scene), int(d.time * 1e6))
        h.update(bytes(pose))
        lib.bbl_put(b, BB_POSE, ctypes.byref(pose), ctypes.sizeof(pose), int(d.time * 1e6))
        if k % FRAME_EVERY == 0:
            eye.update_scene(d, camera="head")
            rgb = eye.render()
            h.update(rgb.tobytes())
            lib.bbl_put(b, BB_FRAME, rgb.ctypes.data, rgb.nbytes, int(d.time * 1e6))
        if video is not None and k % 2 == 0:
            view.update_scene(d, camera=cam)
            big = view.render()
            inset.update_scene(d, camera="head")
            small = inset.render()
            frame = np.zeros((vh, vw + FRAME, 3), np.uint8)
            frame[:, :vw] = big
            frame[:FRAME, vw:] = small
            video.stdin.write(frame.tobytes())
        if k == steps:
            break
        # motion in
        deadline = time.monotonic() + 5.0
        while True:
            n = lib.bbl_get(b, BB_MOTION, ctypes.byref(motion), ctypes.sizeof(motion), ctypes.byref(cnt))
            if n == ctypes.sizeof(motion) and (not a.lockstep or motion.for_step == k):
                kp[:], kd[:], qt[:], ff[:] = motion.kp, motion.kd, motion.q, motion.tau
                have_motion = True
                break
            if not a.lockstep:
                break
            if time.monotonic() > deadline:
                sys.exit(f"dog.py: no motion for step {k} in 5 s (is the motor area running?)")
            time.sleep(0.0001)
        for _ in range(sub):
            if have_motion:
                tau = kp * (qt - d.qpos[7:19]) - kd * d.qvel[6:18] + ff
                d.ctrl[:] = np.clip(tau, lo, hi)
            mujoco.mj_step(m, d)
        if not a.lockstep:
            ahead = (k + 1) * CONTROL_DT - (time.monotonic() - t0)
            if ahead > 0:
                time.sleep(ahead)
    lib.bbl_emit(b, BB_BODY, BB_EV_NOTE, b"body down", 9, int(d.time * 1e6))
    if video is not None:
        video.stdin.close()
        video.wait()
    w_, x_, y_, z_ = d.qpos[3:7]
    yaw = math.degrees(math.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_)))
    out = {"seconds": a.seconds, "steps": steps, "pos": [round(float(v), 3) for v in d.qpos[0:3]], "yaw_deg": round(yaw, 1),
           "fell": fell, "frames": steps // FRAME_EVERY + 1, "sha256": h.hexdigest(), "lockstep": a.lockstep,
           "wall_s": round(time.monotonic() - t0, 2),
           "objects": {n: [round(float(v), 2) for v in d.xpos[bid][:2]] for n, bid in objs}, "log": log}
    print(json.dumps(out))
    if a.json:
        json.dump(out, open(a.json, "w"))


if __name__ == "__main__":
    main()
