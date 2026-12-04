"""Writes the benchmark initramfs (newc cpio, uncompressed, no root needed): /init, the
llama.cpp binary, the model, the prompt and /args, plus /dev/console, /dev/null, /proc,
/sys. Uncompressed so the kernel spends no time inflating it.

usage: python3 bench/linux/initramfs.py <out.cpio> <init> <llama-completion> <model.gguf>
                                         <prompt.txt> <threads> <n_gen>
"""
import sys
from pathlib import Path

out, init, llama, model, prompt, threads, n_gen = sys.argv[1:8]


def entry(f, name, mode, data=b"", rdev=(0, 0), ino=[1]):
    ino[0] += 1
    nm = name.encode() + b"\0"
    hdr = "070701" + "".join(f"{v:08x}" for v in [ino[0], mode, 0, 0, 1, 0, len(data), 0, 0, rdev[0], rdev[1], len(nm), 0])
    f.write(hdr.encode() + nm)
    f.write(b"\0" * ((4 - (110 + len(nm)) % 4) % 4))
    f.write(data)
    f.write(b"\0" * ((4 - len(data) % 4) % 4))


args = ["/llama-completion", "-m", "/model.gguf", "-f", "/prompt.txt", "-n", n_gen, "-t", threads, "-tb", threads,
        "-c", "2048", "--temp", "0", "-no-cnv", "--no-display-prompt", "--no-warmup"]
with open(out, "wb") as f:
    for d in ["dev", "proc", "sys"]:
        entry(f, d, 0o040755)
    entry(f, "dev/console", 0o020600, rdev=(5, 1))
    entry(f, "dev/null", 0o020666, rdev=(1, 3))
    entry(f, "init", 0o100755, Path(init).read_bytes())
    entry(f, "llama-completion", 0o100755, Path(llama).read_bytes())
    entry(f, "model.gguf", 0o100644, Path(model).read_bytes())
    entry(f, "prompt.txt", 0o100644, Path(prompt).read_bytes())
    entry(f, "args", 0o100644, ("\n".join(args) + "\n").encode())
    entry(f, "TRAILER!!!", 0)
print(out)
