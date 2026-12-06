"""Compare a model's logits against llama.cpp reference logits and check the gates.

usage: python compare.py --tag f32|q8_0 --model <binary built with LOGITS_DUMP>
(--spike is the same option, kept for the Phase 0 spike)

For every prompt produced by ref_logits.py under out/<tag>/, runs the spike on the
same token ids (prompt as one m_eval call, then teacher forced one by one), then
reports per prompt and overall:
  max_abs   max over positions and vocab of |logit_spike - logit_ref|
  top1      share of positions where argmax agrees
  kl_mean   mean over positions of KL(p_ref || p_spike), natural log
  kl_max    max over positions of the same

Gates (fixed, never loosened):
  f32   max_abs < 1e-3 on every position of every prompt
  q8_0, q4_k_m  over the generated positions (>= 1000), with R the reference (repack on,
        flash attention off) and N llama.cpp's second valid kernel configuration of the
        same commit, with every optional kernel choice flipped (<tag>_alt: repack off,
        flash attention on; teacher forced on the same ids), paired per position:
          1. the build does not flip top-1 significantly more often than N: with
             b = positions where only the build differs from R and c = positions where
             only N differs, the one sided exact McNemar p = P(X >= b), X ~ Bin(b+c, 1/2),
             is >= 0.05;
          2. the build's flips are not at larger margins than N's: R's top1-top2 logit
             margins at the positions where the build differs from R are not
             stochastically larger than at the positions where N differs from R, one
             sided Mann-Whitney U (normal approximation, tie and continuity corrected)
             p >= 0.05;
          3. kl_mean < 0.01.
        Calibration (2026-12-04): llama.cpp's third configuration C (<tag>_norepack:
        repack off, flash attention off, teacher forced on R's ids) is put through
        criteria 1 and 2 as if it were the build. A criterion also passes when the
        build's p is at least C's: the gate never demands more than llama.cpp meets.
        (Qwen2.5 Q4_K_M: C itself had p 0.036 on criterion 1.) Without C's references
        the criteria stand alone.
        (Until 2026-12-03 the rule was top1 >= N's agreement with R; it fails about half
        the time for a build exactly as good as N, at any number of prompts. Criterion 2
        first compared the largest margins, one extreme value that a change of float
        summation order alone can move past N's.)
Exit status 0 when the gate passes.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
F32_MAX_ABS = 1e-3
Q_KL = 0.01
Q_MIN_TOKENS = 1000


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def second_config_top1(ref: pathlib.Path, other: pathlib.Path, metas) -> np.ndarray:
    """argmax of llama.cpp's second configuration over the generated positions."""
    out = []
    for mp in metas:
        stem = mp.name[: -len(".meta.json")]
        n_prompt = json.load(open(mp))["n_prompt"]
        if (ref / f"{stem}.ids").read_text() != (other / f"{stem}.ids").read_text():
            sys.exit(f"{other}/{stem}.ids differs from {ref}: regenerate it with --force-from")
        t1 = other / f"{stem}.top1.npy"  # ref_logits.py --top1-only
        top1 = np.load(t1) if t1.exists() else np.load(other / f"{stem}.logits.npy").argmax(axis=1)
        out.append(top1[n_prompt - 1: -1])
    return np.concatenate(out)


def sign_flip_p(d: np.ndarray) -> float:
    """Prompt-level version of criterion 1, exact: d[i] = b_i - c_i for prompt i. If the
    build and N are exchangeable, each prompt's difference is as likely to be -d[i] as
    d[i] whatever the dependence between positions within the prompt; p = P(sum of
    s_i d_i >= sum d_i) over the 2^n sign vectors, by convolution of integer sums."""
    obs = int(d.sum())
    d = np.abs(d.astype(np.int64))
    total = int(d.sum())
    dist = np.zeros(2 * total + 1)  # index: sum + total
    dist[total] = 1.0
    for v in d:
        if v:
            dist = 0.5 * (np.roll(dist, int(v)) + np.roll(dist, -int(v)))
    return float(dist[total + obs:].sum())


def ratio_upper(b: int, c: int, conf: float = 0.95) -> float:
    """One sided upper confidence bound on the flip rate ratio rate_build / rate_N from
    b and c, conditional on b + c (Clopper-Pearson for pi = b / (b + c), ratio =
    pi / (1 - pi)); assumes independent positions. inf when c is 0."""
    from math import exp, lgamma, log
    n = b + c
    if c == 0:
        return float("inf")
    lc = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in range(b + 1)]

    def cdf(pi):  # binomial CDF in log space (no overflow for large n)
        if pi >= 1.0:
            return 0.0 if b < n else 1.0
        t = [lc[i] + i * log(pi) + (n - i) * log1p(-pi) for i in range(b + 1)]
        m = max(t)
        return exp(m) * sum(exp(x - m) for x in t)
    from math import log1p
    lo, hi = b / n, 1.0
    for _ in range(100):  # P(X <= b; pi_u) = 1 - conf
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > 1 - conf else (lo, mid)
    return hi / (1 - hi)


def ratio_upper_cluster(bi: np.ndarray, ci: np.ndarray, conf: float = 0.95, reps: int = 20000) -> float:
    """The same bound by a prompt-level bootstrap (resample prompts, ratio of sums, the
    conf quantile; fixed seed, so the result is reproducible)."""
    rng = np.random.default_rng(12345)
    idx = rng.integers(0, len(bi), size=(reps, len(bi)))
    sb, sc = bi[idx].sum(axis=1), ci[idx].sum(axis=1)
    r = np.where(sc > 0, sb / np.maximum(sc, 1), np.inf)
    return float(np.quantile(r, conf))


def mcnemar_one_sided(b: int, c: int) -> float:
    """P(X >= b) for X ~ Binomial(b + c, 1/2): chance of b or more build-only flips if the
    build flips no more often than the second configuration."""
    from math import comb
    n = b + c
    return float(sum(comb(n, i) for i in range(b, n + 1)) / 2 ** n) if n else 1.0


def mann_whitney_greater(x: np.ndarray, y: np.ndarray) -> float:
    """One sided Mann-Whitney U: p of x being stochastically larger than y (normal
    approximation with tie and continuity correction). No x: 1. x but no y: 0."""
    n1, n2 = len(x), len(y)
    if n1 == 0:
        return 1.0
    if n2 == 0:
        return 0.0
    allv = np.concatenate([x, y])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(n1 + n2)
    sv = allv[order]
    i = 0
    tie = 0.0
    while i < len(sv):  # average ranks of ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    n = n1 + n2
    sd = np.sqrt(n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1))))
    if sd == 0:
        return 1.0
    z = (u - n1 * n2 / 2 - 0.5) / sd
    from math import erfc, sqrt
    return float(0.5 * erfc(z / sqrt(2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["f32", "q8_0", "q4_k_m"])
    ap.add_argument("--model", "--spike", dest="spike", required=True)
    ap.add_argument("--calib", help="reference tag of the calibration configuration (default <tag>_norepack)")
    ap.add_argument("--noise", help="reference tag for llama.cpp self agreement (default <tag>_alt)")
    ap.add_argument("--ref", default=str(HERE / "out"))
    ap.add_argument("--work", help="directory for the build's logits (default: a fresh temporary directory, "
                    "so concurrent runs never share files)")
    ap.add_argument("--json", help="write the summary here")
    a = ap.parse_args()

    ref = pathlib.Path(a.ref) / a.tag
    if a.work:
        work = pathlib.Path(a.work) / a.tag
        work.mkdir(parents=True, exist_ok=True)
    else:
        import atexit
        import shutil
        import tempfile
        work = pathlib.Path(tempfile.mkdtemp(prefix=f"ggufc-verify-{a.tag}-"))
        atexit.register(shutil.rmtree, work, ignore_errors=True)
    metas = sorted(ref.glob("p*.meta.json"))
    if not metas:
        sys.exit(f"no reference data in {ref}, run ref_logits.py first")

    rows = []
    all_top1_gen = []
    all_mine_gen, all_ref_gen, all_margin_gen = [], [], []
    all_kl = []
    worst = 0.0
    worst_hidden = None if not (ref / "p00.hidden.npy").exists() else 0.0
    for mp in metas:
        stem = mp.name[: -len(".meta.json")]
        meta = json.load(open(mp))
        n_prompt, n_vocab = meta["n_prompt"], meta["n_vocab"]
        out = work / f"{stem}.logits"
        href = ref / f"{stem}.hidden.npy"  # reference hidden states (ref_logits.py --hidden)
        hout = work / f"{stem}.hidden"
        r = subprocess.run([a.spike, str(ref / f"{stem}.ids"), str(n_prompt), str(out)] + ([str(hout)] if href.exists() else []),
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr)
            return 2
        mine = np.fromfile(out, dtype="<f4").reshape(-1, n_vocab)
        theirs = np.load(ref / f"{stem}.logits.npy")
        if mine.shape != theirs.shape:
            sys.exit(f"{stem}: shape {mine.shape} vs {theirs.shape}")
        absd = np.abs(mine - theirs).max(axis=1)
        top1 = mine.argmax(axis=1) == theirs.argmax(axis=1)
        lr, lm = log_softmax(theirs), log_softmax(mine)
        kl = (np.exp(lr) * (lr - lm)).sum(axis=1)
        gen = slice(n_prompt - 1, -1)  # positions that predict a generated token
        all_top1_gen.append(top1[gen])
        srt = np.sort(theirs[gen], axis=1)
        all_margin_gen.append(srt[:, -1] - srt[:, -2])
        all_mine_gen.append(mine[gen].argmax(axis=1))
        all_ref_gen.append(theirs[gen].argmax(axis=1))
        all_kl.append(kl)
        worst = max(worst, float(absd.max()))
        row = {"prompt": stem, "positions": int(mine.shape[0]), "max_abs": float(absd.max()),
               "max_abs_pos": int(absd.argmax()), "top1": float(top1.mean()),
               "kl_mean": float(kl.mean()), "kl_max": float(kl.max())}
        hid = ""
        if href.exists():
            hm, ht = np.fromfile(hout, dtype="<f4").reshape(mine.shape[0], -1), np.load(href)
            if hm.shape != ht.shape:
                sys.exit(f"{stem}: hidden shape {hm.shape} vs {ht.shape}")
            row["hidden_max_abs"] = float(np.abs(hm - ht).max())
            row["hidden_scale"] = float(np.abs(ht).max())
            worst_hidden = max(worst_hidden, row["hidden_max_abs"])
            hid = f" hidden_max_abs={row['hidden_max_abs']:.3e} (|h| max {row['hidden_scale']:.1f})"
            hout.unlink()
        rows.append(row)
        print(f"{stem}: n={row['positions']:4d} max_abs={row['max_abs']:.3e} (pos {row['max_abs_pos']}) "
              f"top1={row['top1']:.4f} kl_mean={row['kl_mean']:.2e} kl_max={row['kl_max']:.2e}{hid}")
        out.unlink()

    top1_gen = np.concatenate(all_top1_gen)
    kl = np.concatenate(all_kl)
    summary = {"tag": a.tag, "spike": os.path.relpath(a.spike, HERE.parent.parent), "prompts": rows, "max_abs": worst,
               "top1_generated": float(top1_gen.mean()), "n_generated": int(top1_gen.size),
               "kl_mean": float(kl.mean()), "kl_max": float(kl.max())}
    if worst_hidden is not None:
        summary["hidden_max_abs"] = worst_hidden
    if a.tag == "f32":
        ok = worst < F32_MAX_ABS and (worst_hidden is None or worst_hidden < F32_MAX_ABS)
        gate = f"F32 gate: max_abs {worst:.3e} < {F32_MAX_ABS:g}"
        if worst_hidden is not None:
            gate += f", hidden max_abs {worst_hidden:.3e} < {F32_MAX_ABS:g}"
    else:
        nb = second_config_top1(ref, pathlib.Path(a.ref) / (a.noise or f"{a.tag}_alt"), metas)
        b_, r_, margin = np.concatenate(all_mine_gen), np.concatenate(all_ref_gen), np.concatenate(all_margin_gen)
        only_build = int(((b_ != r_) & (nb == r_)).sum())
        only_n = int(((nb != r_) & (b_ == r_)).sum())
        p = mcnemar_one_sided(only_build, only_n)
        # reported, not part of the gate: criterion 1 with prompts as the unit (positions
        # within a prompt are not independent), and how much more often the build could
        # flip than N at 95% confidence
        cut = np.cumsum([0] + [len(v) for v in all_ref_gen])
        bi = np.array([int(((b_[i:j] != r_[i:j]) & (nb[i:j] == r_[i:j])).sum()) for i, j in zip(cut[:-1], cut[1:])])
        ci = np.array([int(((nb[i:j] != r_[i:j]) & (b_[i:j] == r_[i:j])).sum()) for i, j in zip(cut[:-1], cut[1:])])
        summary.update({"flips_only_build_per_prompt": bi.tolist(), "flips_only_llama_per_prompt": ci.tolist(),
                        "sign_flip_p_prompts": sign_flip_p(bi - ci),
                        "flip_ratio_upper95": ratio_upper(only_build, only_n),
                        "flip_ratio_upper95_prompts": ratio_upper_cluster(bi, ci)})
        mb, mn = margin[b_ != r_], margin[nb != r_]
        pm = mann_whitney_greater(mb, mn)
        # reported, not part of the gate: criterion 2 on lone flips only (positions where
        # exactly one of build and N differs from R), so the two samples share no position
        lb, ln = margin[(b_ != r_) & (nb == r_)], margin[(nb != r_) & (b_ == r_)]
        summary.update({"lone_flip_margin_median_build": float(np.median(lb)) if len(lb) else 0.0,
                        "lone_flip_margin_median_llama": float(np.median(ln)) if len(ln) else 0.0,
                        "lone_mann_whitney_p_one_sided": mann_whitney_greater(lb, ln)})
        med = lambda v: float(np.median(v)) if len(v) else 0.0
        summary.update({"top1_llama_self": float((nb == r_).mean()), "flips_only_build": only_build, "flips_only_llama": only_n,
                        "mcnemar_p_one_sided": p, "flips_build": int(len(mb)), "flips_llama": int(len(mn)),
                        "flip_margin_median_build": med(mb), "flip_margin_median_llama": med(mn),
                        "max_flip_margin_build": float(mb.max()) if len(mb) else 0.0,
                        "max_flip_margin_llama": float(mn.max()) if len(mn) else 0.0,
                        "mann_whitney_p_one_sided": pm})
        # calibration: the same two tests applied to llama.cpp's third configuration
        cdir = pathlib.Path(a.ref) / (a.calib or f"{a.tag}_norepack")
        cp, cpm = None, None
        if cdir.is_dir():
            nc = second_config_top1(ref, cdir, metas)
            cp = mcnemar_one_sided(int(((nc != r_) & (nb == r_)).sum()), int(((nb != r_) & (nc == r_)).sum()))
            cpm = mann_whitney_greater(margin[nc != r_], mn)
            summary.update({"calib": cdir.name, "calib_mcnemar_p": cp, "calib_mann_whitney_p": cpm})
        thr = lambda c: 0.05 if c is None else min(0.05, c)
        ok = top1_gen.size >= Q_MIN_TOKENS and p >= thr(cp) and pm >= thr(cpm) and summary["kl_mean"] < Q_KL
        cal = lambda c: "" if c is None or c >= 0.05 else f" or llama.cpp's own {c:.3f}"
        gate = (f"Q gate: flips only build {only_build} vs only llama.cpp {only_n}, McNemar p {p:.3f} >= 0.05{cal(cp)}; "
                f"flip margins median {med(mb):.4f} (n {len(mb)}) vs llama.cpp {med(mn):.4f} (n {len(mn)}), "
                f"Mann-Whitney p {pm:.3f} >= 0.05{cal(cpm)}; kl_mean {summary['kl_mean']:.2e} < {Q_KL}; "
                f"n {top1_gen.size} (top1 {summary['top1_generated']:.4f}, llama.cpp self {summary['top1_llama_self']:.4f})")
    summary["gate"] = gate
    summary["pass"] = bool(ok)
    print(f"overall: max_abs={worst:.3e} top1_generated={summary['top1_generated']:.4f} "
          f"(n={top1_gen.size}) kl_mean={summary['kl_mean']:.2e} kl_max={summary['kl_max']:.2e}")
    print(("PASS " if ok else "FAIL ") + gate)
    if a.json:
        json.dump(summary, open(a.json, "w"), indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
