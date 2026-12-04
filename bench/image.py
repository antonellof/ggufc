"""The compiled model as a kernel image vs the same model as a hosted process, same Mac.

usage: python3 bench/image.py <generated dir> [runs] [n_gen]    (stdlib only)

Needs the hosted freestanding build and the images of the directory:
    make -C <dir> FREESTANDING=1 image image-initrd
    make -C <dir> image I=build/image-4k IMAGE_DEFS=-DM_PAGE_4K
Configurations, runs interleaved, one discarded warm-up round first:
    hosted          build/fs/model -p QUESTION n_gen (a macOS process)
    image           QEMU virt + HVF, weights linked into the image, RAM in 2 MiB blocks
    image-4k        the same with RAM in 4 KiB pages
    image-initrd    weights.bin passed as the initrd, size and CRC-32 checked at boot
Per run: wall clock from spawning the process to the first byte of the answer (for
QEMU: VM creation, image and initrd load, boot, prompt), and the engine's own numbers
(the image's boot milestones from the generic timer). Writes
bench/results/<stamp>-image-<dir>.json with the medians and every run.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

D = Path(sys.argv[1]).resolve()
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
N_GEN = int(sys.argv[3]) if len(sys.argv) > 3 else 128
Q = "What is the capital of France?"
# one virtual CPU per core the model was built for (M_CORES in model.h)
CORES = next(int(l.split()[2]) for l in (D / "model.h").read_text().splitlines() if l.startswith("#define M_CORES "))
QEMU = ["qemu-system-aarch64", "-M", "virt", "-accel", "hvf", "-cpu", "host", "-smp", str(CORES), "-m", "1G", "-nographic", "-no-reboot"]
ARGS = f"max_tokens={N_GEN} shutdown=1 prompt={Q}"
CONFIGS = {
    "hosted": ([str(D / "build/fs/model"), "-p", Q, str(N_GEN)], False),
    "image": (QEMU + ["-kernel", str(D / "build/image/model.img"), "-append", ARGS], True),
    "image-4k": (QEMU + ["-kernel", str(D / "build/image-4k/model.img"), "-append", ARGS], True),
    "image-initrd": (QEMU + ["-kernel", str(D / "build/image-initrd/model.img"), "-initrd", str(D / "weights.bin"), "-append", ARGS], True),
}


def run(cmd, banner):
    """(ms to the first answer byte, total ms, stdout, stderr)"""
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = b""
    first = None
    while True:
        b = os.read(p.stdout.fileno(), 4096)
        if not b:
            break
        if first is None:
            seen = out + b
            start = seen.index(b"\n") + 1 if banner and b"\n" in seen else (0 if not banner else None)
            if start is not None and len(seen) > start:
                first = (time.perf_counter() - t0) * 1e3
        out += b
    err = p.stderr.read()
    p.wait()
    return first, (time.perf_counter() - t0) * 1e3, out.decode(errors="replace"), err.decode(errors="replace")


def stats(text):
    line = next(l for l in reversed(text.replace("\r", "").splitlines()) if l.startswith("{"))
    return json.loads(line)


rows = {k: [] for k in CONFIGS}
for r in range(RUNS + 1):
    for name, (cmd, banner) in CONFIGS.items():
        first, total, out, err = run(cmd, banner)
        if r == 0:
            continue  # warm-up
        j = stats(out if banner else err)
        rows[name].append({"wall_first_byte_ms": first, "wall_total_ms": total, "engine": j, "answer_head": out[:160]})

med = {}
for name, rs in rows.items():
    m = {"wall_first_byte_ms": statistics.median(x["wall_first_byte_ms"] for x in rs),
         "decode_tok_s": statistics.median(x["engine"]["decode_tok_s"] for x in rs)}
    e = rs[0]["engine"]
    for k in ["first_token_ms", "first_token_ms_since_entry", "prefill_ms", "mmu_on_ms", "cores_up_ms", "weights_checked_ms"]:
        if k in e:
            m[k] = statistics.median(x["engine"][k] for x in rs)
    med[name] = m

sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
res = {
    "date_utc": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
    "dir": D.name, "cores": CORES, "question": Q, "n_gen": N_GEN, "runs": RUNS, "statistic": "median",
    "machine": {"chip": sh("sysctl -n machdep.cpu.brand_string"), "os": platform.platform(), "qemu": sh("qemu-system-aarch64 --version | head -1")},
    "model_c_banner": (D / "model.c").read_text().splitlines()[0],
    "git": sh(f"git -C {Path(__file__).resolve().parent.parent} rev-parse HEAD"),
    "method": {
        "wall_first_byte_ms": "spawn of the process (macOS process or QEMU) to the first byte of the answer on stdout; for QEMU this includes VM setup, loading the image (and initrd), boot, MMU, prefill. Page cache warm.",
        "first_token_ms_since_entry": "image: generic timer at the boot stub's first instruction to the first sampled token.",
        "decode_tok_s": "engine's own timer, (n_gen - 1) / time after the first token; the image uses the generic timer, the hosted build CLOCK_MONOTONIC.",
    },
    "median": med,
    "runs_raw": rows,
}
out = Path(__file__).resolve().parent / "results" / f"{res['date_utc']}-image-{D.name}.json"
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({"file": str(out), "median": med}, indent=1))
