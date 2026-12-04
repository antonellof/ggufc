"""C fast path == Python reference on every test input (label exact, confidence 1e-12)."""
import subprocess
import sys

import numpy as np

from common import HERE, OUT, load_split


def main() -> int:
    texts, _ = load_split("test")
    if any("\n" in t for t in texts):
        sys.exit("a test text contains a newline")
    ref = np.load(OUT / "lr_test_ref.npz")
    r = subprocess.run([str(HERE / "build" / "fastpath_check")], input="\n".join(texts) + "\n",
                       capture_output=True, text=True, check=True)
    got = [l.split() for l in r.stdout.splitlines()]
    lab = np.array([int(g[0]) for g in got])
    conf = np.array([float(g[1]) for g in got])
    bad_label = int((lab != ref["pred"]).sum())
    max_conf_diff = float(np.abs(conf - ref["conf"]).max())
    ok = len(got) == len(texts) and bad_label == 0 and max_conf_diff < 1e-12
    print(f"{'PASS' if ok else 'FAIL'}: {len(got)} inputs, label mismatches {bad_label}, "
          f"max |conf_c - conf_py| {max_conf_diff:.3g}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
