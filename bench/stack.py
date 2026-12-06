"""Worst-case stack depth of a generated library, from the compiler's own numbers.

    python3 bench/stack.py <generated dir> [--json out.json]

Compiles model.c (the library: model, kernels, tokenizer) and rt.c (the freestanding math
and memory functions) as the Makefile does, with -fstack-usage, which makes the compiler
write each function's frame size. The call graph comes from the disassembly of the same
objects (direct calls: bl / b to a symbol). The generated code has no recursion and no
function pointers in the library, so the deepest path from each public entry point is an
exact bound under the compiler's frame sizes; a cycle or an indirect call (blr / br) is
reported, and the bound is then not claimed. Frames marked dynamic by the compiler are
reported too (the generated C has no VLAs or alloca, so there should be none).
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile


def sh(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--json")
    ap.add_argument("--cc", default="cc")
    ap.add_argument("--cflags", default="-O3 -mcpu=native")
    a = ap.parse_args()
    d = pathlib.Path(a.dir).resolve()
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ggufc-stack-"))
    flags = ["-std=c99", *a.cflags.split(), "-ffreestanding", "-fno-stack-protector", "-fno-stack-check", "-fstack-usage"]
    frames, dynamic, objs = {}, [], []
    for src in ["model.c", "rt.c"]:
        o = tmp / (src[:-2] + ".o")
        sh([a.cc, *flags, "-c", str(d / src), "-o", str(o)], cwd=d)
        objs.append(o)
        for line in (tmp / (src[:-2] + ".su")).read_text().splitlines():
            # file:line:col:function<TAB>bytes<TAB>static|dynamic[,bounded]
            loc, size, kind = line.split("\t")
            fn = loc.rsplit(":", 1)[-1]
            frames[fn] = max(frames.get(fn, 0), int(size))
            if "dynamic" in kind:
                dynamic.append(fn)
    calls, indirect, defined = {}, set(), set()
    for o in objs:
        cur = None
        # -r: in an object file a call's target is a relocation (ARM64_RELOC_BRANCH26 sym)
        for line in sh(["objdump", "-d", "-r", "--no-show-raw-insn", str(o)]).splitlines():
            m = re.match(r"^[0-9a-f]+ <_?([A-Za-z0-9_.$]+)>:", line)
            if m:
                cur = m.group(1)
                defined.add(cur)
                calls.setdefault(cur, set())
                continue
            if cur is None:
                continue
            m = re.search(r"\s(bl|b)\s+(?:0x[0-9a-f]+\s+)?<_?([A-Za-z0-9_.$]+)(?:\+0x[0-9a-f]+)?>", line)
            if m and m.group(2) != cur and not m.group(2).startswith(("ltmp", "LBB", "Ltmp")):
                calls[cur].add(m.group(2))
            m = re.search(r"(?:RELOC_BRANCH26|R_AARCH64_(?:CALL|JUMP)26)\s+_?([A-Za-z0-9_.$]+)", line)
            if m and m.group(1) != cur:
                calls[cur].add(m.group(1))
            if re.search(r"\s(blr|braa|blraa|br)\s", line):
                indirect.add(cur)
    # a jump inside a function to one of its own local labels is not a call
    external = sorted({g for cs in calls.values() for g in cs if g not in defined and g not in frames})
    calls = {f: {g for g in cs if g in defined or g in frames} for f, cs in calls.items()}
    cycle = []

    def depth(f, path):
        if f in path:
            cycle.append(path[path.index(f):] + [f])
            return 0
        sub = [depth(g, path + [f]) for g in calls.get(f, ())]
        return frames.get(f, 0) + max(sub, default=0)

    entries = sorted(f for f in defined if f.startswith("m_") and not f.startswith("m_cuts"))
    res = {f: depth(f, []) for f in entries}
    worst = max(res.values(), default=0)
    out = {"dir": str(d), "cc": sh([a.cc, "--version"]).splitlines()[0], "cflags": a.cflags,
           "entries": res, "worst_bytes": worst, "worst_entry": max(res, key=res.get) if res else None,
           "functions": len(frames), "external_calls": external, "dynamic_frames": sorted(set(dynamic)),
           "indirect_calls_in": sorted(indirect), "cycles": cycle[:5],
           "exact": not dynamic and not cycle and not (indirect & set(defined)) and not external}
    for f, v in sorted(res.items(), key=lambda x: -x[1]):
        print(f"{v:8d}  {f}")
    print(f"worst {worst} bytes ({out['worst_entry']}); dynamic frames {out['dynamic_frames']}; "
          f"indirect calls in {out['indirect_calls_in']}; cycles {len(cycle)}; external {external}", file=sys.stderr)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
