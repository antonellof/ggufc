"""Tier 1 baseline: SmolLM2-135M-Instruct + linear probe, "LLM only".

Features: final hidden state after the last RMSNorm (the vector the output head reads),
mean pooled over tokens, concatenated with the last token's vector (2 x 576). The text
is fed raw, no chat template, no BOS (llama.cpp adds no BOS for this model).
Probe: standardize + multinomial logistic regression; C chosen on validation.

Hidden states come from the HF checkpoint in float32 with PyTorch (the spike matches
it to 1e-4 on logits, see tests/parity). Test token ids are written for the C latency
measurement of the LLM forward.

Writes out/tier1.npz: val_proba, test_proba, val_pred, test_pred, and out/test_ids.txt.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import OUT, load_split

MODEL = os.environ.get("SMOLLM_DIR", os.path.expanduser("~/Dev/ggufc-ref/models/SmolLM2-135M-Instruct"))


def hidden(model, tok, texts, bs=64):
    feats = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[-1].float()  # after the final norm
        m = enc["attention_mask"].unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1)
        last = h[torch.arange(h.shape[0]), enc["attention_mask"].sum(1) - 1]
        feats.append(torch.cat([mean, last], dim=1).numpy())
    return np.concatenate(feats)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()

    splits = {s: load_split(s) for s in ("train", "validation", "test")}
    cache = OUT / "tier1_feats.npz"
    if cache.exists():
        z = np.load(cache)
        X = {s: z[s] for s in splits}
    else:
        X = {}
        for s, (texts, _) in splits.items():
            t0 = time.time()
            X[s] = hidden(model, tok, texts)
            print(f"{s}: {X[s].shape} in {time.time() - t0:.1f}s")
        np.savez(cache, **X)

    with open(OUT / "test_ids.txt", "w") as f:
        for t in splits["test"][0]:
            f.write(" ".join(str(i) for i in tok(t, add_special_tokens=False)["input_ids"]) + "\n")

    sc = StandardScaler().fit(X["train"])
    Xs = {s: sc.transform(v) for s, v in X.items()}
    ytr, yva, yte = splits["train"][1], splits["validation"][1], splits["test"][1]
    best = None
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(Xs["train"], ytr)
        acc = (clf.predict(Xs["validation"]) == yva).mean()
        print(f"C={C}: val acc {acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    acc, C, clf = best
    vp, tp = clf.predict_proba(Xs["validation"]), clf.predict_proba(Xs["test"])
    vpred, tpred = clf.classes_[vp.argmax(1)], clf.classes_[tp.argmax(1)]
    np.savez(OUT / "tier1.npz", val_proba=vp, test_proba=tp, val_pred=vpred, test_pred=tpred)
    res = {"probe_C": C, "val_acc": float((vpred == yva).mean()), "test_acc": float((tpred == yte).mean()),
           "test_acc_in_scope": float((tpred == yte)[yte != 42].mean()),
           "test_oos_recall": float((tpred == yte)[yte == 42].mean())}
    json.dump(res, open(OUT / "tier1.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
