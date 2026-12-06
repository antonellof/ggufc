"""Compiler cost: how long ggufc convert and the C build take, and how much code they produce.

usage: python3 bench/cost.py [runs] [model.gguf ...]   (stdlib only; cargo build --release first)
Default models: the F32, Q8_0 and Q4_K_M GGUFs of SmolLM2-135M, Qwen2.5-0.5B and Llama 3.2 1B in
$MODEL_DIR (default ~/Dev/ggufc-ref/models). Target host-neon, ctx 2048, 1 core.

Per model: convert wall clock and build (make) wall clock, median of the runs; generated lines per
file (all lines, blank and comment lines included); size of each file; __text of the model library
object and of the executable. Also the lines of each converter crate and of the architecture
templates. Writes bench/results/<stamp>-compiler-cost.json.
"""
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("MODEL_DIR", Path.home() / "Dev/ggufc-ref/models"))
GGUFC = ROOT / "target/release/ggufc"
TARGET = ROOT / "targets/host-neon.toml"
DEFAULT = [f"{m}-{q}.gguf" for m in ("smollm2-135m-instruct", "qwen2.5-0.5b-instruct", "llama-3.2-1b-instruct")
           for q in ("f32", "q8_0", "q4_k_m")]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def timed(cmd, **kw):
    t0 = time.perf_counter_ns()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    return (time.perf_counter_ns() - t0) / 1e6


def text_bytes(obj):
    # size -m: "Section __text: N" for an executable, "Section (__TEXT, __text): N" for an object
    for line in sh(["size", "-m", str(obj)]).splitlines():
        if "Section __text:" in line or "Section (__TEXT, __text):" in line:
            return int(line.rsplit(":", 1)[1].split()[0])
    return None


def ctx_bytes(model_c):
    # the planned size the generated code checks: sizeof(m_ctx) == N
    for line in model_c.read_text().splitlines():
        if "m_ram_is_exact" in line and "sizeof(m_ctx) ==" in line:
            return int(line.split("==")[1].split("UL")[0])
    return None


def arena_bytes(model_h):
    # activation arenas: M_ARENA_F32 floats, M_ARENA_I8 bytes, M_ARENA_U16 halves
    size = {"M_ARENA_F32": 4, "M_ARENA_I8": 1, "M_ARENA_U16": 2}
    total = 0
    for line in model_h.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "#define" and parts[1] in size:
            total += int(parts[2]) * size[parts[1]]
    return total


def lines(p):
    with open(p, "rb") as f:
        return sum(1 for _ in f)


def crate_lines():
    out = {}
    for c in sorted((ROOT / "crates").iterdir()):
        src = c / "src"
        if src.is_dir():
            out[c.name] = sum(lines(f) for f in src.rglob("*.rs"))
    return out


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    models = [Path(m) for m in sys.argv[2:]] or [MODELS / m for m in DEFAULT]
    work = Path(tempfile.mkdtemp())
    res = []
    try:
        for m in models:
            out = work / m.stem
            conv, build = [], []
            for _ in range(runs):
                shutil.rmtree(out, ignore_errors=True)
                conv.append(timed([str(GGUFC), "convert", str(m), "--target", str(TARGET), "--ctx", "2048", "-o", str(out)]))
                build.append(timed(["make", "-C", str(out)]))
            files = {f.name: {"lines": lines(f), "bytes": f.stat().st_size}
                     for f in sorted(out.iterdir()) if f.suffix in (".c", ".h", ".S")}
            res.append({
                "model": m.name,
                "gguf_bytes": m.stat().st_size,
                "convert_ms": statistics.median(conv),
                "build_ms": statistics.median(build),
                "convert_ms_runs": conv,
                "build_ms_runs": build,
                "weights_bin_bytes": (out / "weights.bin").stat().st_size,
                "m_ctx_bytes": ctx_bytes(out / "model.c"),
                "arena_bytes": arena_bytes(out / "model.h"),
                "generated": files,
                "library_text_bytes": text_bytes(out / "build/model.o"),
                "executable_text_bytes": text_bytes(out / "build/model"),
            })
            print(f"{m.name}: convert {res[-1]['convert_ms']:.0f} ms, build {res[-1]['build_ms']:.0f} ms", file=sys.stderr)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    git = sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).strip()
    dirty = sh(["git", "-C", str(ROOT), "status", "--porcelain"]).strip()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    doc = {
        "date_utc": stamp,
        "runs": runs,
        "statistic": "median",
        "machine": {
            "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]).strip(),
            "ncpu": sh(["sysctl", "-n", "hw.ncpu"]).strip(),
            "os": platform.mac_ver()[0],
        },
        "ggufc": {"git": git + ("-dirty" if dirty else ""), "target": TARGET.name, "ctx": 2048, "cores": 1,
                  "cc": sh(["cc", "--version"]).splitlines()[0]},
        "method": {
            "convert_ms": "wall clock of ggufc convert (release build), output folder removed before each run",
            "build_ms": "wall clock of make in the generated folder (compile and link, CFLAGS of the generated Makefile)",
            "generated": "every .c, .h and .S file the converter writes; lines include blank and comment lines",
            "text_bytes": "size -m, Section __text",
        },
        "converter_lines": crate_lines(),
        "models": res,
    }
    dst = ROOT / "bench/results" / f"{stamp}-compiler-cost.json"
    dst.write_text(json.dumps(doc, indent=1) + "\n")
    print(dst)


if __name__ == "__main__":
    main()
