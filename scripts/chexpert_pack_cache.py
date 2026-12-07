"""Optional: pack every CheXpert image used by the study into one uint8 array (avoids small-file I/O during training).

Each image gets exactly the pre-transform step of src/data/components/CHEXPERT.py:
    Image.open(path).convert("L") -> TF.resize([256, 256], BILINEAR) -> uint8 [256, 256]
so CHEXPERT(cache_path=...) returns bit-identical tensors (checked by chexpert_check_cache.py).

Inputs : the label CSVs in data/CHEXPERT/Pleural_Effusion/ (pre-train, FT pool, test; the allocation files are
         subsets of the FT pool, checked here).
Outputs: data/CHEXPERT/cache/chexpert_256_uint8.npy   (N x 256 x 256 uint8, np.load(mmap_mode="r"))
         data/CHEXPERT/cache/chexpert_256_index.csv   (path, row)
Usage  : python scripts/chexpert_pack_cache.py --workers 16
Then set data.cache_path=${paths.data_dir}/CHEXPERT/cache/chexpert_256_uint8.npy (configs/data/chexpert.yaml).
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = os.path.join(REPO, "data", "CHEXPERT", "Pleural_Effusion")
OUT = os.path.join(REPO, "data", "CHEXPERT", "cache")
NPY = os.path.join(OUT, "chexpert_256_uint8.npy")
IDX = os.path.join(OUT, "chexpert_256_index.csv")
LABEL_CSVS = ["train_labels_pretrain.csv", "val_labels_pretrain.csv", "train_labels.csv", "val_labels.csv",
              "test_labels.csv"]


def load(path: str) -> np.ndarray:
    img = Image.open(path).convert("L")
    img = TF.resize(img, [256, 256], interpolation=InterpolationMode.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def work(args):
    start, paths, npy = args
    mm = np.load(npy, mmap_mode="r+")
    for i, p in enumerate(paths):
        mm[start + i] = load(p)
    mm.flush()
    del mm
    return start, len(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args()
    t0 = time.time()
    paths = pd.unique(pd.concat([pd.read_csv(os.path.join(D, f), usecols=["path"])["path"] for f in LABEL_CSVS]))
    print(f"{len(paths)} unique images from {len(LABEL_CSVS)} label CSVs", flush=True)
    pool = set(pd.concat([pd.read_csv(os.path.join(D, f), usecols=["path"])["path"]
                          for f in ["train_labels.csv", "val_labels.csv"]]))
    alloc = glob.glob(os.path.join(D, "K9000", "*", "*.csv.gz"))
    missing = 0
    for f in alloc:
        missing += int((~pd.read_csv(f, usecols=["path"])["path"].isin(pool)).sum())
    print(f"allocation files: {len(alloc)}; paths outside the FT pool: {missing}", flush=True)
    if missing:
        raise SystemExit("allocation paths outside the FT pool; refusing to build an incomplete cache")
    os.makedirs(OUT, exist_ok=True)
    tmp_npy, tmp_idx = NPY + ".tmp.npy", IDX + ".tmp"
    mm = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.uint8, shape=(len(paths), 256, 256))
    del mm
    jobs = [(s, list(paths[s:s + a.chunk]), tmp_npy) for s in range(0, len(paths), a.chunk)]
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for _, n in ex.map(work, jobs):
            done += n
            if done % 20000 < a.chunk:
                print(f"{done}/{len(paths)}  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame({"path": paths, "row": np.arange(len(paths))}).to_csv(tmp_idx, index=False)
    os.replace(tmp_npy, NPY)
    os.replace(tmp_idx, IDX)
    print(f"wrote {NPY} ({os.path.getsize(NPY) / 1e9:.2f} GB) and {IDX} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
