#!/usr/bin/env python3
"""Decision gate: the generated decision heads (vjev_decide) against Vision-Jev in float64.

usage: vjev_decide_compare.py <vjev_decide binary> --base QWEN35_DIR --repo VISION_JEV_SRC
         --adapter VJEV_DIR --frames DIR --truth DIR [--samples set.jsonl ...] [--json out]

Runs the binary once per frame with all noul questions about it (one shared prefix),
then checks, per question:
  ids   the prompt ids (prefix, image, question) equal the Hugging Face processor's
        rendering of Vision-Jev's conversation (image pads as image rows);
  head  p equals the float64 port of the noul head on the binary's own q within 1e-5;
  e2e   against vjev_ref.py --dtype float64 (<truth>/<id>.npz): same decision (p >= 0.5)
        and Bernoulli KL(truth || p) < 0.01.
With --llama DIR (a quantized build; DIR holds llama_vjev's question vectors <id>.q
from the same quantized files, vjev_llama.py) e2e is instead: against the float64
decisions the build flips no significantly more questions than llama.cpp (one sided
exact McNemar p >= 0.05) and its per question KL is not significantly larger (one sided
exact Wilcoxon p >= 0.05).
Needs the Vision-Jev venv (torch, transformers, safetensors).
"""
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HEAD_TOL, KL_MAX = 1e-5, 0.01


def noul_head(heads, temp, q):
    q = q.astype(np.float64)
    w = {k: heads[f"noul.net.{k}"].astype(np.float64) for k in ("0.weight", "0.bias", "1.weight", "1.bias", "3.weight", "3.bias")}
    x = (q - q.mean()) / np.sqrt(q.var() + 1e-5) * w["0.weight"] + w["0.bias"]
    from math import erf, sqrt
    h = w["1.weight"] @ x + w["1.bias"]
    h = np.array([0.5 * v * (1 + erf(v / sqrt(2))) for v in h])
    logit = float((w["3.weight"] @ h + w["3.bias"])[0])
    return 1 / (1 + np.exp(-logit / temp))


def kl(t, p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return t * np.log(t / p) + (1 - t) * np.log((1 - t) / (1 - p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    for k in ("base", "repo", "adapter", "frames", "truth"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--json")
    ap.add_argument("--llama")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo).resolve()))
    from safetensors.numpy import load_file
    from transformers import AutoProcessor
    from vision_jev.train.sft import conversation

    proc = AutoProcessor.from_pretrained(a.base, local_files_only=True)
    pad = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    heads = load_file(Path(a.adapter) / "decision_heads.safetensors")
    temp = json.loads((Path(a.adapter) / "temperatures.json").read_text())["noul"]
    by_frame = defaultdict(list)
    for sp in a.samples:
        for line in Path(sp).read_text().splitlines():
            s = json.loads(line) if line.strip() else None
            if s and s["task_type"] == "noul" and s.get("image"):
                s["image"] = str((Path(sp).parent / s["image"]).resolve())
                by_frame[(Path(s["image"]).stem, s.get("state_text") or "-")].append(s)
    work = Path(a.truth) / "ggufc"
    work.mkdir(exist_ok=True)
    rows, ok = [], True
    for (frame, state), samples in sorted(by_frame.items()):
        pre = str(work / frame)
        r = subprocess.run([a.binary, str(Path(a.frames) / f"{frame}.rgb"), pre, state] + [s["question"] for s in samples],
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"{frame}: {r.stderr[-1000:]}")
        probs = [float(line.split()[1]) for line in r.stdout.splitlines()]
        times = [float(line.split()[-2]) for line in r.stderr.splitlines()]
        pre_ids = [int(x) for x in Path(pre + ".pre.ids").read_text().split()]
        post_ids = [int(x) for x in Path(pre + ".post.ids").read_text().split()]
        for i, s in enumerate(samples):
            text = proc.apply_chat_template(conversation(s, include_answer=False), tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
            hf = proc(text=[text], images=[__import__("PIL.Image").Image.open(s["image"]).convert("RGB")], return_tensors="np")["input_ids"][0].tolist()
            hf = [-1 if t == pad else t for t in hf]
            mine = pre_ids + [-1] * hf.count(-1) + post_ids + [int(x) for x in Path(f"{pre}.{i}.ids").read_text().split()]
            q = np.fromfile(f"{pre}.{i}.q", dtype="<f4")
            p, ph = probs[i], noul_head(heads, temp, q)
            t = float(np.load(Path(a.truth) / f"{s['id']}.npz")["probs"][0])
            row = {"id": s["id"], "ids_equal": mine == hf, "p": p, "p_head_f64": ph, "p_truth": t,
                   "head_err": abs(p - ph), "kl": float(kl(t, p)), "same_decision": (p >= 0.5) == (t >= 0.5),
                   "frame_ms": times[0], "question_ms": times[1 + i]}
            if a.llama:
                pl = noul_head(heads, temp, np.fromfile(Path(a.llama) / f"{s['id']}.q", dtype="<f4"))
                row.update({"p_llama": float(pl), "kl_llama": float(kl(t, pl)), "same_decision_llama": bool((pl >= 0.5) == (t >= 0.5))})
            rows.append(row)
            good = bool(row["ids_equal"] and row["head_err"] <= HEAD_TOL and (a.llama or (row["kl"] < KL_MAX and row["same_decision"])))
            ok &= good
            extra = f" llama {row['p_llama']:.6f}" if a.llama else ""
            print(f"{s['id']:18s} p {p:.6f} truth {t:.6f}{extra} |dp| {abs(p - t):.1e} head err {row['head_err']:.1e} "
                  f"KL {row['kl']:.1e} ids {'equal' if row['ids_equal'] else 'DIFFER'} {'' if good else 'FAIL'}")
    if a.llama:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from compare import mcnemar_one_sided
        from voc_compare import wilcoxon_greater
        b = sum(1 for r in rows if not r["same_decision"] and r["same_decision_llama"])
        c = sum(1 for r in rows if r["same_decision"] and not r["same_decision_llama"])
        p_flip = mcnemar_one_sided(b, c)
        p_kl = wilcoxon_greater([r["kl"] - r["kl_llama"] for r in rows])
        ok &= p_flip >= 0.05 and p_kl >= 0.05
        print(f"quantized: flips vs float64 ggufc {sum(not r['same_decision'] for r in rows)} llama.cpp "
              f"{sum(not r['same_decision_llama'] for r in rows)} (only ggufc {b}, only llama.cpp {c}) McNemar p {p_flip:.3g}; "
              f"KL mean ggufc {np.mean([r['kl'] for r in rows]):.2e} llama.cpp {np.mean([r['kl_llama'] for r in rows]):.2e} Wilcoxon p {p_kl:.3g}")
    print(f"{'PASS' if ok else 'FAIL'} decision gate: {len(rows)} questions, ids equal {sum(r['ids_equal'] for r in rows)}, "
          f"head err max {max(r['head_err'] for r in rows):.1e} <= {HEAD_TOL:g}, KL max {max(r['kl'] for r in rows):.1e}"
          f"{' (quantized: not a bound)' if a.llama else f' < {KL_MAX:g}'}, "
          f"same decision {sum(r['same_decision'] for r in rows)}/{len(rows)}; |dp| max {max(abs(r['p'] - r['p_truth']) for r in rows):.1e}; "
          f"frame {np.median([r['frame_ms'] for r in rows]):.0f} ms, question {np.median([r['question_ms'] for r in rows]):.0f} ms (median)")
    if a.json:
        Path(a.json).write_text(json.dumps({"questions": rows, "pass": ok}, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
