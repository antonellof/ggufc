"""Reference token ids and logits from llama.cpp for every prompt in prompts.txt.

For each prompt line (literal "\\n" is turned into a newline) the harness
`llama_logits` (built from llama_logits.c against the pinned llama.cpp) tokenizes the
text, evaluates the prompt as one batch, then generates --n-gen tokens greedily.

Output, per prompt i, in <out>/<tag>/:
  p{i:02d}.prompt.txt  the raw prompt text
  p{i:02d}.ids         input token ids, one per line (the spike reads this)
  p{i:02d}.meta.json   n_prompt, n_gen, n_vocab, model, kv type
  p{i:02d}.tokens.npy  int32 [n]           input token ids
  p{i:02d}.logits.npy  float32 [n, vocab]  logits after feeding token j
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="output subfolder, e.g. f32 or q8_0")
    ap.add_argument("--prompts", default=str(HERE / "prompts.txt"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--kv", default="f32", choices=["f32", "f16"])
    ap.add_argument("--harness", default=str(HERE / "llama_logits"))
    ap.add_argument("--force-from", help="teacher force the token ids of this reference tag")
    ap.add_argument("--hidden", action="store_true", help="also save the final normalized hidden states (<stem>.hidden.npy)")
    ap.add_argument("--top1-only", action="store_true",
                    help="save only the argmax of every position (<stem>.top1.npy), not the logits; enough for a "
                         "second configuration, which the gate compares by top-1 only")
    a = ap.parse_args()

    out = pathlib.Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    lines = [l.rstrip("\n") for l in open(a.prompts, encoding="utf-8") if l.strip()]
    for i, line in enumerate(lines):
        stem = out / f"p{i:02d}"
        text = line.replace("\\n", "\n")
        (out / f"p{i:02d}.prompt.txt").write_text(text, encoding="utf-8")
        cmd = [a.harness, a.model, str(out / f"p{i:02d}.prompt.txt"), str(a.n_gen), str(stem),
               str(a.threads), a.kv]
        env = dict(os.environ)
        if a.force_from:
            env["LLAMA_FORCE_IDS"] = str(pathlib.Path(a.out) / a.force_from / f"p{i:02d}.ids")
        if a.hidden:
            env["LLAMA_HIDDEN"] = "1"
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode != 0:
            sys.stderr.write(r.stderr[-4000:])
            return 1
        n_prompt, n_gen, n_vocab = map(int, open(f"{stem}.meta").read().split())
        toks = np.fromfile(f"{stem}.tok", dtype="<i4")
        logits = np.fromfile(f"{stem}.logits", dtype="<f4").reshape(-1, n_vocab)
        assert toks.shape[0] == n_prompt + n_gen == logits.shape[0]
        np.save(f"{stem}.tokens.npy", toks)
        if a.top1_only:
            np.save(f"{stem}.top1.npy", logits.argmax(axis=1).astype("<i4"))
        else:
            np.save(f"{stem}.logits.npy", logits)
        if a.hidden:
            hidden = np.fromfile(f"{stem}.hidden", dtype="<f4").reshape(n_prompt + n_gen, -1)
            np.save(f"{stem}.hidden.npy", hidden)
            pathlib.Path(f"{stem}.hidden").unlink()
        (out / f"p{i:02d}.ids").write_text("".join(f"{t}\n" for t in toks))
        json.dump({"n_prompt": n_prompt, "n_gen": n_gen, "n_vocab": n_vocab,
                   "model": str(a.model), "kv": a.kv, "threads": a.threads},
                  open(f"{stem}.meta.json", "w"))
        for ext in (".tok", ".logits", ".meta"):
            pathlib.Path(f"{stem}{ext}").unlink()
        print(f"p{i:02d}: n_prompt={n_prompt} n_gen={n_gen} first_ids={toks[:6].tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
