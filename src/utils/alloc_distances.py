"""REVISION N19: latent separation of fully fine-tuned models across subgroup allocations (Fig 17).

For every selected full fine-tuning run (one per pre-training checkpoint x data split, tidy run tables), the TV between
the two groups of the attribute whose allocation was varied is computed on the run's test-set features.pt. It uses the
same estimator as every other TV in the paper (tidy_distances.compute_tvd on the full feature space, per class Y and
averaged over Y = 0 / 1).

The published Fig 17 used TV on principal components of a pickled subset of runs (keyed by fine-tuning seed, so later
runs overwrote earlier ones) and hand-typed pre-trained reference values.

    python src/utils/alloc_distances.py [setting ...] [--workers W]

Output: processed_results/alloc_distances/tv_by_alloc_<setting>.parquet, one row per run.
(run as a script, like tidy_distances.py, to avoid src/utils/__init__.py)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tidy_distances import _group_masks, _read_meta, compute_tvd, load_llrt_run  # noqa: E402
from tidy_utils import REPO, TIDY_DIR  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT_DIR = os.path.join(REPO, "processed_results", "alloc_distances")

# setting -> (run table, test metadata, id column)
SETTINGS = {
    "mimic_densenet121_fullft": ("mimic_densenet121_fullft", "data/MIMIC/Pleural_Effusion/test_labels.csv.gz", "dicom_id"),
    "ham_vitb16_fullft": ("ham_vitb16_fullft", "data/HAM10000/test_labels.csv", "image_id"),
    "civilcomments_bert_fullft": ("civilcomments_bert_fullft", "data/CIVILCOMMENTS/test_labels.csv", "id"),
    "chexpert_densenet121_fullft": ("chexpert_densenet121_fullft_seeds42_43_44_cross",
                                    "data/CHEXPERT/Pleural_Effusion/test_labels.csv", "p"),
}


def selected_runs(table):
    d = pd.read_parquet(os.path.join(TIDY_DIR, f"runs_{table}.parquet"))
    d = d[d["selected"] & (d["eval_group"] == "all")]
    return d[["attribute", "attr_code", "alpha", "pretrain_seed", "split_seed", "source"]].reset_index(drop=True)


def run_one(job):
    t0 = time.time()
    F, df = load_llrt_run(job["source"], job["meta"])
    y = df["Y"].to_numpy(dtype=float)
    masks = _group_masks(y, df[job["attr_code"]].to_numpy(dtype=float))
    rec = {k: job[k] for k in ("attribute", "attr_code", "alpha", "pretrain_seed", "split_seed", "source")}
    with np.errstate(invalid="ignore", divide="ignore"):
        for c in (0, 1):
            rec[f"TV_y{c}"] = float(compute_tvd(F[masks[(c, 0)]], F[masks[(c, 1)]]))
            rec[f"n_g0_y{c}"], rec[f"n_g1_y{c}"] = int(masks[(c, 0)].sum()), int(masks[(c, 1)].sum())
    rec["TV"] = (rec["TV_y0"] + rec["TV_y1"]) / 2   # unweighted mean over classes, as the paper's TV
    rec["seconds"] = time.time() - t0
    return rec


def run_setting(name, workers=1):
    table, meta_path, id_col = SETTINGS[name]
    runs = selected_runs(table)
    meta = _read_meta(meta_path, id_col, sorted(runs["attr_code"].unique()))
    if name.startswith("chexpert"):
        meta["id"] = meta["id"].astype(str)
    jobs = [{**r, "meta": meta} for r in runs.to_dict("records")]
    print(f"{name}: {len(jobs)} runs", flush=True)
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(run_one, jobs, chunksize=4))
    else:
        rows = [run_one(j) for j in jobs]
    out = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"tv_by_alloc_{name}.parquet")
    out.to_parquet(path, index=False)
    print(f"{name}: wrote {path} ({len(out)} rows, {out['seconds'].sum():.0f}s of work)", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = ap.parse_args(argv)
    for s in a.settings:
        run_setting(s, a.workers)


if __name__ == "__main__":
    main()
