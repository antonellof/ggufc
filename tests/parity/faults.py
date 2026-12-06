"""Sensitivity of the quantized gate: inject one realistic fault at a time into the generated
portable C kernels of SmolLM2-135M (Q8_0 and Q4_K_M), run the unchanged gate (compare.py through
ggufc verify) against the 32-prompt references, and record which criteria fire.

usage: python3 tests/parity/faults.py [fault ...]   (after cargo build --release and ref32.sh for smollm2)
Writes tests/parity/results/faults-smollm2.json. Each fault is a one-line text change of
kernels_generic.c in a fresh generated directory; "none" is the unchanged build and
"benign" a pure rounding change (softmax sum in float instead of double), which a good gate
should not reject.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "target/release/ggufc"
MODELS = Path(os.environ.get("MODELS", Path.home() / "Dev/ggufc-ref/models"))
REF = ROOT / "tests/parity/out/p32/smollm2"

COMMON = {
    "none": [],
    "benign_softmax_float_sum": [("    double sum = 0.0;\n    for (int i = 0; i < n; i++) {\n        const float e = expf(x[i] - max);",
                                  "    float sum = 0.0f;\n    for (int i = 0; i < n; i++) {\n        const float e = expf(x[i] - max);"),
                                 ("        sum += (double)e;", "        sum += e;")],
    "rmsnorm_eps_x10": [("const float scale = 1.0f / sqrtf(mean + eps);", "const float scale = 1.0f / sqrtf(mean + 10.0f * eps);")],
    "attn_drops_newest_key_after_128": [("    const int gqa = n_head / n_kv_head;\n", "    const int gqa = n_head / n_kv_head;\n    if (n_pos > 128) n_pos--;\n")],
    "rope_last_pair_not_rotated": [("        for (int i = 0; i < hd / 2; i++) {\n            const float x0 = v[2 * i];",
                                    "        for (int i = 0; i < hd / 2 - 1; i++) {\n            const float x0 = v[2 * i];")],
}
FAULTS = {
    "q8_0": dict(COMMON, **{
        "q8_act_round_toward_zero": [("q[blk * 32 + i] = (int8_t)nearbyintf(xb[i] * id);", "q[blk * 32 + i] = (int8_t)(xb[i] * id);")],
        "q8_act_scale_128_overflow": [("const float dd = amax / 127.0f;", "const float dd = amax / 128.0f;")],
    }),
    "q4_k_m": dict(COMMON, **{
        "q4k_min_mask_5_bits": [("mn[j] = s12[j + 4] & 63;", "mn[j] = s12[j + 4] & 31;")],
        "q4k_scale_high_bits_shift": [("sc[j] = (uint8_t)((s12[j + 4] & 0xF) | ((s12[j - 4] >> 6) << 4));",
                                       "sc[j] = (uint8_t)((s12[j + 4] & 0xF) | ((s12[j - 4] >> 6) << 3));")],
        "q6k_high_bit_lost_in_one_subblock": [("(((qh[l] >> (2 * k)) & 3) << 4)", "(((qh[l] >> (2 * k)) & (k == 3 ? 1 : 3)) << 4)")],
        "q8k_act_truncate": [("const int v = k_nearest_int(iscale * xb[j]);", "const int v = (int)(iscale * xb[j]);")],
    }),
}


def run(quant, name, edits):
    d = ROOT / f"out/fault-{quant}-{name}"
    subprocess.run(["rm", "-rf", str(d)], check=True)
    subprocess.run([str(G), "convert", str(MODELS / f"smollm2-135m-instruct-{quant}.gguf"), "--target",
                    str(ROOT / "targets/host-generic.toml"), "--ctx", "2048", "-o", str(d)], check=True, capture_output=True)
    k = d / "kernels_generic.c"
    src = k.read_text()
    for a, b in edits:
        if src.count(a) != 1:
            sys.exit(f"{quant} {name}: patch site found {src.count(a)} times")
        src = src.replace(a, b)
    k.write_text(src)
    js = d / "verify.json"
    r = subprocess.run([str(G), "verify", str(d), "--tag", quant, "--ref", str(REF), "--json", str(js)],
                       capture_output=True, text=True)
    if not js.exists():
        return {"fault": name, "quant": quant, "error": (r.stdout + r.stderr)[-2000:]}
    v = json.loads(js.read_text())
    keep = ["max_abs", "top1_generated", "top1_llama_self", "kl_mean", "kl_max", "flips_only_build", "flips_only_llama",
            "mcnemar_p_one_sided", "mann_whitney_p_one_sided", "flip_margin_median_build", "flip_margin_median_llama",
            "calib_mcnemar_p", "calib_mann_whitney_p", "pass", "gate"]
    out = {"fault": name, "quant": quant, "edits": edits}
    out.update({x: v.get(x) for x in keep})
    out["c1_flips_fail"] = not (v["mcnemar_p_one_sided"] >= 0.05 or v["mcnemar_p_one_sided"] >= v.get("calib_mcnemar_p", 2))
    out["c2_margins_fail"] = not (v["mann_whitney_p_one_sided"] >= 0.05 or v["mann_whitney_p_one_sided"] >= v.get("calib_mann_whitney_p", 2))
    out["c3_kl_fail"] = not (v["kl_mean"] < 0.01)
    print(f"{quant:7s} {name:36s} pass={v['pass']!s:5s} b/c={v['flips_only_build']}/{v['flips_only_llama']} "
          f"p1={v['mcnemar_p_one_sided']:.3g} p2={v['mann_whitney_p_one_sided']:.3g} kl={v['kl_mean']:.2e}", file=sys.stderr)
    return out


def main():
    """python faults.py [fault name ...]"""
    # with fault names as arguments, rerun only those and update them in the result file
    only = set(sys.argv[1:])
    dst = ROOT / "tests/parity/results/faults-smollm2.json"
    old = {(r["quant"], r["fault"]): r for r in json.loads(dst.read_text())["results"]} if only else {}
    res = [run(q, n, e) if not only or n in only else old[(q, n)] for q, fs in FAULTS.items() for n, e in fs.items()]
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    doc = {"model": "smollm2-135m-instruct", "target": "host-generic", "ggufc_git": git,
           "references": "tests/parity/out/p32/smollm2 (ref32.sh, llama.cpp b12952)", "results": res}
    dst.write_text(json.dumps(doc, indent=1) + "\n")
    print(dst)


if __name__ == "__main__":
    main()
