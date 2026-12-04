"""Tier 0 learners, thresholds and the tiered result.

Learners (fit on train only):
  rules  keyword rules over word unigrams/bigrams: a feature seen >= 3 times whose
         majority intent has precision >= 0.8 becomes a rule; the matching rule with
         the highest smoothed precision n_max / (n + 1) decides, that is the confidence.
  tree   decision tree on binary word unigram/bigram features, depth chosen on
         validation; confidence = leaf purity.
  lr     multinomial logistic regression on hashed word + char n-gram counts, C chosen
         on validation, then pruned (largest |w| kept) and quantized to int16 with one
         global scale, scores accumulated in int32. This is exactly what fastpath.c
         computes; every lr number below is for this deployable model.

Tiered system: tier 0 answers when its confidence >= tau, otherwise tier 1 (the LLM
probe from tier1_probe.py). tau is the smallest value on a grid whose tiered accuracy
on VALIDATION is at most 1 point below tier 1 alone; test is only used for the report.

Writes out/tier0.json (all tables) and out/lr_model.npz (the model for emit_c.py).
"""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from common import OUT, featurize, label_names, load_split, word_features

OOS = 42
GRID = np.round(np.concatenate([np.arange(0.0, 0.90, 0.01), np.arange(0.90, 1.0, 0.002)]), 4)
REPORT_TAUS = (0.90, 0.95, 0.99)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def tiered(pred0, conf0, pred1, y, tau):
    use0 = conf0 >= tau
    pred = np.where(use0, pred0, pred1)
    return float(use0.mean()), float((pred == y).mean()), float((pred0[use0] == y[use0]).mean()) if use0.any() else None


def evaluate(name, val0, test0, t1, yva, yte, extra=None):
    (pv, cv), (pt, ct) = val0, test0
    acc1_val = float((t1["val_pred"] == yva).mean())
    acc1_test = float((t1["test_pred"] == yte).mean())
    tau = None
    for g in GRID:  # smallest tau (largest coverage) within 1 point on validation
        _, acc, _ = tiered(pv, cv, t1["val_pred"], yva, g)
        if acc >= acc1_val - 0.01:
            tau = float(g)
            break
    row = {"learner": name, "val_acc_alone": float((pv == yva).mean()), "test_acc_alone": float((pt == yte).mean()),
           "at_tau": {}}
    for g in REPORT_TAUS:
        cov, acc, acc_answered = tiered(pt, ct, t1["test_pred"], yte, g)
        row["at_tau"][str(g)] = {"test_coverage": cov, "test_tiered_acc": acc, "test_acc_of_answered": acc_answered,
                                 "test_loss_points": 100 * (acc1_test - acc)}
    if tau is not None:
        vcov, vacc, _ = tiered(pv, cv, t1["val_pred"], yva, tau)
        cov, acc, acc_answered = tiered(pt, ct, t1["test_pred"], yte, tau)
        row["chosen"] = {"tau": tau, "val_coverage": vcov, "val_tiered_acc": vacc, "test_coverage": cov,
                         "test_tiered_acc": acc, "test_acc_of_answered": acc_answered,
                         "test_loss_points": 100 * (acc1_test - acc),
                         "gate_pass": bool(cov >= 0.5 and acc1_test - acc <= 0.01)}
    else:
        row["chosen"] = None
    if extra:
        row.update(extra)
    return row


def rules_learner(Xtr, ytr, n_classes):
    Xb = (Xtr > 0).astype(np.float32).tocsc()
    support = np.asarray(Xb.sum(axis=0)).ravel()
    feats = np.where(support >= 3)[0]
    counts = np.zeros((len(feats), n_classes), dtype=np.int64)
    for j, f in enumerate(feats):
        rows = Xb.indices[Xb.indptr[f]:Xb.indptr[f + 1]]
        counts[j] = np.bincount(ytr[rows], minlength=n_classes)
    nmax = counts.max(1)
    prec = nmax / counts.sum(1)
    keep = prec >= 0.8
    rule_conf = np.zeros(Xtr.shape[1])
    rule_cls = np.full(Xtr.shape[1], -1)
    rule_conf[feats[keep]] = nmax[keep] / (counts.sum(1)[keep] + 1)
    rule_cls[feats[keep]] = counts[keep].argmax(1)

    def predict(X):
        X = X.tocsr()
        pred = np.full(X.shape[0], OOS)
        conf = np.zeros(X.shape[0])
        for i in range(X.shape[0]):
            fs = X.indices[X.indptr[i]:X.indptr[i + 1]]
            c = rule_conf[fs]
            if c.size and c.max() > 0:
                k = fs[c.argmax()]
                pred[i], conf[i] = rule_cls[k], rule_conf[k]
        return pred, conf

    return predict, int(keep.sum())


def lr_quantized(clf, keep_nnz):
    W = clf.coef_.astype(np.float64)  # [classes, buckets]
    flat = np.abs(W).ravel()
    if keep_nnz < flat.size:
        thr = np.partition(flat, flat.size - keep_nnz)[flat.size - keep_nnz]
        W = np.where(np.abs(W) >= thr, W, 0.0)
    b = clf.intercept_.astype(np.float64)
    scale = max(np.abs(W).max(), np.abs(b).max()) / 32767.0
    Wq = np.round(W / scale).astype(np.int32)
    bq = np.round(b / scale).astype(np.int32)
    return Wq, bq, scale


def lr_predict_q(Wq, bq, scale, X):
    """Integer scores exactly as in C: int32 sum of count * int16 weight, plus bias."""
    S = (X.astype(np.int64) @ Wq.T.astype(np.int64)) + bq[None, :]  # X holds small integer counts
    p = softmax(S.astype(np.float64) * scale)
    return p.argmax(1), p.max(1), S


def main() -> int:
    names = label_names()
    n_classes = len(names)
    (ttr, ytr), (tva, yva), (tte, yte) = load_split("train"), load_split("validation"), load_split("test")
    t1 = dict(np.load(OUT / "tier1.npz"))
    t1info = json.load(open(OUT / "tier1.json"))
    rows = []

    # rules
    Wtr, Wva, Wte = word_features(ttr), word_features(tva), word_features(tte)
    predict, n_rules = rules_learner(Wtr, ytr, n_classes)
    rows.append(evaluate("rules", predict(Wva), predict(Wte), t1, yva, yte, {"n_rules": n_rules}))
    print("rules done", rows[-1]["val_acc_alone"])

    # tree
    best = None
    for depth in (20, 40, 80, 160):
        tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Wtr, ytr)
        acc = (tree.predict(Wva) == yva).mean()
        print(f"tree depth {depth}: val acc {acc:.4f}, leaves {tree.get_n_leaves()}")
        if best is None or acc > best[0]:
            best = (acc, depth, tree)
    _, depth, tree = best

    def tree_pc(X):
        p = tree.predict_proba(X)
        return tree.classes_[p.argmax(1)], p.max(1)

    rows.append(evaluate("tree", tree_pc(Wva), tree_pc(Wte), t1, yva, yte,
                         {"depth": depth, "leaves": int(tree.get_n_leaves())}))

    # logistic regression on hashed n-gram counts
    Xtr, Xva, Xte = featurize(ttr), featurize(tva), featurize(tte)
    best = None
    for C in (1.0, 3.0, 10.0, 30.0):
        clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
        acc = (clf.predict(Xva) == yva).mean()
        print(f"lr C={C}: val acc {acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    acc_full, C, clf = best
    assert list(clf.classes_) == list(range(n_classes))
    nnz_full = int((clf.coef_ != 0).sum())
    sweep = []
    for keep in (25_000, 50_000, 100_000, 200_000, 400_000, nnz_full):
        Wq, bq, scale = lr_quantized(clf, keep)
        pv, _, _ = lr_predict_q(Wq, bq, scale, Xva)
        sweep.append({"keep_nnz": keep, "val_acc": float((pv == yva).mean())})
        print(f"lr keep {keep}: val acc {sweep[-1]['val_acc']:.4f}")
    # smallest model within 0.5 point of the unpruned float model on validation
    chosen = next(s for s in sweep if s["val_acc"] >= acc_full - 0.005)
    Wq, bq, scale = lr_quantized(clf, chosen["keep_nnz"])
    pv, cv, _ = lr_predict_q(Wq, bq, scale, Xva)
    pt, ct, _ = lr_predict_q(Wq, bq, scale, Xte)
    row = evaluate("lr", (pv, cv), (pt, ct), t1, yva, yte,
                   {"C": C, "val_acc_float_unpruned": float(acc_full), "nnz_unpruned": nnz_full,
                    "prune_sweep": sweep, "keep_nnz": chosen["keep_nnz"], "nnz_after_quant": int((Wq != 0).sum()),
                    "scale": scale})
    rows.append(row)
    np.savez(OUT / "lr_model.npz", Wq=Wq, bq=bq, scale=scale, tau=row["chosen"]["tau"] if row["chosen"] else 1.0)
    np.savez(OUT / "lr_test_ref.npz", pred=pt, conf=ct)

    res = {"tier1": t1info, "learners": rows, "n_test": int(len(yte)), "n_val": int(len(yva))}
    json.dump(res, open(OUT / "tier0.json", "w"), indent=2)
    print(f"\ntier 1 alone: val acc {t1info['val_acc']:.4f}, test acc {t1info['test_acc']:.4f}")
    for r in rows:
        ch = r["chosen"]
        s = (f"tau={ch['tau']:.3f} test coverage={ch['test_coverage']:.3f} tiered acc={ch['test_tiered_acc']:.4f} "
             f"loss={ch['test_loss_points']:+.2f}pt gate={'PASS' if ch['gate_pass'] else 'FAIL'}") if ch else "no tau"
        print(f"{r['learner']:5s} alone val={r['val_acc_alone']:.4f} test={r['test_acc_alone']:.4f} | {s}")
        for g, v in r["at_tau"].items():
            print(f"        tau {g}: coverage {v['test_coverage']:.3f}, tiered acc {v['test_tiered_acc']:.4f}, "
                  f"loss {v['test_loss_points']:+.2f}pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
