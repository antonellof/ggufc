"""Shared data loading and the hashed n-gram featurizer.

The featurizer is defined byte for byte so that fastpath.c reproduces it exactly:

  1. Normalize: every byte of the UTF-8 input; ASCII A-Z is lowercased; bytes that
     are ASCII letters, digits, or >= 0x80 are word bytes; everything else separates
     words. Words longer than MAX_WORD bytes are truncated.
  2. Features, each hashed with 32 bit FNV-1a over (kind byte, payload bytes):
       kind 'w': each word
       kind 'b': each pair of consecutive words, joined by one space
       kind 'c': each char n-gram, n = 3..5, of '<' + word + '>'
     bucket = hash & (N_BUCKETS - 1). Features are counts (repeats add up).
"""
import json
import os
import pathlib

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

N_BUCKETS_LOG2 = 18
N_BUCKETS = 1 << N_BUCKETS_LOG2
MAX_WORD = 32
MAX_WORDS = 64
CHAR_N = (3, 4, 5)

DATA = pathlib.Path(os.environ.get("CLINC_DIR", os.path.expanduser("~/Dev/ggufc-ref/data/clinc_oos_plus")))
HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"


def load_split(name: str):
    t = pq.read_table(DATA / f"{name}.parquet")
    return t.column("text").to_pylist(), np.array(t.column("intent").to_pylist(), dtype=np.int64)


def label_names() -> list:
    t = pq.read_table(DATA / "train.parquet")
    meta = json.loads(t.schema.metadata[b"huggingface"])
    return meta["info"]["features"]["intent"]["names"]


def fnv1a(kind: int, payload: bytes) -> int:
    h = 0x811C9DC5
    for byte in bytes([kind]) + payload:
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def words(text: str) -> list:
    out, cur = [], bytearray()
    for byte in text.encode("utf-8"):
        if 65 <= byte <= 90:
            byte += 32
        if (97 <= byte <= 122) or (48 <= byte <= 57) or byte >= 0x80:
            if len(cur) < MAX_WORD:
                cur.append(byte)
        elif cur:
            out.append(bytes(cur))
            cur = bytearray()
    if cur:
        out.append(bytes(cur))
    return out[:MAX_WORDS]


def features(text: str) -> list:
    """List of bucket ids, with repeats."""
    ws = words(text)
    mask = N_BUCKETS - 1
    f = [fnv1a(ord("w"), w) & mask for w in ws]
    f += [fnv1a(ord("b"), ws[i] + b" " + ws[i + 1]) & mask for i in range(len(ws) - 1)]
    for w in ws:
        padded = b"<" + w + b">"
        for n in CHAR_N:
            for i in range(len(padded) - n + 1):
                f.append(fnv1a(ord("c"), padded[i:i + n]) & mask)
    return f


def featurize(texts: list) -> sp.csr_matrix:
    rows, cols = [], []
    for r, t in enumerate(texts):
        fs = features(t)
        rows += [r] * len(fs)
        cols += fs
    data = np.ones(len(cols), dtype=np.float32)
    m = sp.csr_matrix((data, (rows, cols)), shape=(len(texts), N_BUCKETS), dtype=np.float32)
    m.sum_duplicates()
    return m


def word_features(texts: list) -> sp.csr_matrix:
    """Only word unigram and bigram buckets, as binary indicators (for rules and trees)."""
    rows, cols = [], []
    mask = N_BUCKETS - 1
    for r, t in enumerate(texts):
        ws = words(t)
        fs = {fnv1a(ord("w"), w) & mask for w in ws}
        fs |= {fnv1a(ord("b"), ws[i] + b" " + ws[i + 1]) & mask for i in range(len(ws) - 1)}
        rows += [r] * len(fs)
        cols += sorted(fs)
    data = np.ones(len(cols), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(texts), N_BUCKETS), dtype=np.float32)
