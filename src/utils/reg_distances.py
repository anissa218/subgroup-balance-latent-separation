"""REVISION N20: latent TV of the models in the regularisation experiment (Fig 6 / Table 8).

One pre-training checkpoint per attribute and condition was fine-tuned (the `ckpt_path` of the LLFT runs):
TV-regularised (lambda = 0.01), baseline (lambda = 0) and accuracy-matched controls (lambda = 0, stratified subsample of
the pre-training data; ViewPosition and Procedure only). Their backbones are frozen during last-layer fine-tuning, so
the embeddings are taken from the test-set features.pt of the LLFT runs at 0 % and 100 % allocation x fine-tuning seeds
42 / 43 / 44 (6 runs per checkpoint; the checkpoint value is their mean, as for the main MIMIC distances).

TV is the paper's estimator (tidy_distances.compute_tvd on the full feature space, per class Y, mean over Y = 0 / 1),
computed for every MIMIC attribute, so both the absolute TV of the regularised attribute and the paper's relative TV
(TV of the attribute / mean TV over attributes of the same model) can be reported.

    python src/utils/reg_distances.py [--workers W]

Output: processed_results/regularisation/tv_reg_runs.parquet (one row per run x attribute).
(run as a script, like tidy_distances.py, to avoid src/utils/__init__.py)
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tidy_distances import _group_masks, _read_meta, compute_tvd, load_llrt_run  # noqa: E402
from tidy_utils import MIMIC_ATTRS, REPO  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

OUT_DIR = os.path.join(REPO, "processed_results", "regularisation")
META = ("data/MIMIC/Pleural_Effusion/test_labels.csv.gz", "dicom_id")
REG_ATTRS = ["ViewPosition_binary", "Age_binary", "Support_Devices_binary", "PerformedProcedureStepDescription_binary"]

# (condition, variant, attribute, LLFT family). Fig 6 uses llrt_reg for ViewPosition and llrt_reg2 for the others.
FAMILIES = [("TV-regularised", "", "ViewPosition_binary", "llrt_reg_alloc"),
            ("TV-regularised", "alt_seed44", "ViewPosition_binary", "llrt_reg2_alloc")]
FAMILIES += [("TV-regularised", "", a, "llrt_reg2_alloc") for a in REG_ATTRS[1:]]
FAMILIES += [("Baseline", "", a, "llrt_no_reg_alloc") for a in REG_ATTRS]
FAMILIES += [("Accuracy-matched", f"f{f}", a, f"llrt_handicap_alloc") for a in
             ("ViewPosition_binary", "PerformedProcedureStepDescription_binary") for f in ("002", "005", "010", "025")]


def plan():
    jobs = []
    for cond, variant, attr, fam in FAMILIES:
        stem = f"{fam}_{attr}_{variant}" if fam == "llrt_handicap_alloc" else f"{fam}_{attr}"
        for prop in (0, 100):
            for run in sorted(glob.glob(os.path.join(REPO, "logs", f"{stem}_{prop}", "runs", "*"))):
                if not os.path.exists(os.path.join(run, "features.pt")):
                    continue
                cfg = yaml.safe_load(open(os.path.join(run, ".hydra", "config.yaml")))
                ov = open(os.path.join(run, ".hydra", "overrides.yaml")).read()
                ck = re.search(r"ckpt_path=(\S+)", ov).group(1)
                jobs.append(dict(condition=cond, variant=variant, reg_attribute=attr, family=fam, alpha=prop / 100,
                                 ft_seed=int(cfg["seed"]), checkpoint=re.sub(r"^.*/logs/", "", ck),
                                 source=os.path.relpath(run, REPO)))
    d = pd.DataFrame(jobs)
    # one run per (checkpoint, allocation, fine-tuning seed): the earliest
    return d.sort_values("source").drop_duplicates(["condition", "variant", "reg_attribute", "alpha", "ft_seed"])


def run_one(job):
    t0 = time.time()
    F, df = load_llrt_run(job["source"], job["meta"])
    y = df["Y"].to_numpy(dtype=float)
    base = {k: v for k, v in job.items() if k != "meta"}
    rows = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for a in MIMIC_ATTRS:
            m = _group_masks(y, df[a].to_numpy(dtype=float))
            tv = [float(compute_tvd(F[m[(c, 0)]], F[m[(c, 1)]])) for c in (0, 1)]
            rows.append({**base, "attribute": a, "TV_y0": tv[0], "TV_y1": tv[1], "TV": (tv[0] + tv[1]) / 2})
    for r in rows:
        r["seconds"] = time.time() - t0
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = ap.parse_args(argv)
    p = plan()
    print(p.groupby(["condition", "variant", "reg_attribute"]).agg(n=("source", "size"), checkpoint=("checkpoint", "unique")).to_string(), flush=True)
    meta = _read_meta(*META, MIMIC_ATTRS)
    jobs = [{**r, "meta": meta} for r in p.to_dict("records")]
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            out = [r for rows in ex.map(run_one, jobs) for r in rows]
    else:
        out = [r for j in jobs for r in run_one(j)]
    out = pd.DataFrame(out)
    out["checkpoint"] = out["checkpoint"].astype(str)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "tv_reg_runs.parquet")
    out.to_parquet(path, index=False)
    print(f"wrote {path}: {len(out)} rows from {len(jobs)} runs", flush=True)


if __name__ == "__main__":
    main()
