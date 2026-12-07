"""Check that CHEXPERT(cache_path=...) is bit-identical to the JPEG path.

For a random sample of rows from every label CSV (and one allocation file): the untransformed [1, 256, 256]
tensors must be exactly equal; with the datamodule's train / test transforms and the same torch seed per item,
the transformed tensors must be exactly equal too. Exits non-zero on any mismatch.
Usage: python scripts/chexpert_check_cache.py [--n 400]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from src.data.components.CHEXPERT import CHEXPERT  # noqa: E402
from src.data.chexpert_datamodule import CheXpertDataModule  # noqa: E402

D = os.path.join(REPO, "data", "CHEXPERT", "Pleural_Effusion")
CACHE = os.path.join(REPO, "data", "CHEXPERT", "cache", "chexpert_256_uint8.npy")
CSVS = ["train_labels_pretrain.csv", "val_labels_pretrain.csv", "train_labels.csv", "val_labels.csv", "test_labels.csv",
        "K9000/Insurance_binary/train_50_43.csv.gz"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    dm = CheXpertDataModule()
    rng = np.random.default_rng(0)
    bad = 0
    for f in CSVS:
        p = os.path.join(D, f)
        for name, tf in [("raw", None), ("train_tf", dm.transforms_train), ("test_tf", dm.transforms_test)]:
            j = CHEXPERT(p, transform=tf)
            c = CHEXPERT(p, transform=tf, cache_path=CACHE)
            idx = rng.choice(len(j), size=min(a.n if name == "raw" else a.n // 4, len(j)), replace=False)
            for i in idx:
                torch.manual_seed(int(i))
                x, yj, ij = j[int(i)]
                torch.manual_seed(int(i))
                y, yc, ic = c[int(i)]
                if not (torch.equal(x, y) and yj == yc and ij == ic):
                    bad += 1
                    print(f"MISMATCH {f} {name} row {i}: max abs diff {float((x - y).abs().max()):.3g}")
            print(f"{f:45s} {name:8s} checked {len(idx)}", flush=True)
    print("CACHE CHECK", "FAILED" if bad else "PASSED", f"({bad} mismatches)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
