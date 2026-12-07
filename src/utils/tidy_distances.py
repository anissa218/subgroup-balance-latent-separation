"""Per-checkpoint latent distances between subgroups, as tidy long tables (processed_results/tidy/distances_*.parquet).

The paper only kept mean +- std over the 3 pre-training checkpoints
(processed_results/<ds>/.../pretrain_mean_distances_correct_pcs_stds*.csv). The pre-training run folders were
deleted, so the embeddings are taken from the test-set `features.pt` saved by last-layer fine-tuning (LLRT) runs,
whose backbone is frozen.

Metric definitions are copied from src/utils/distance_utils.py and the driver notebooks
(final_notebooks/pretrained_distances.ipynb, notebooks/fmmimic*_embeddings_analysis.ipynb, final_notebooks/fm_analysis.ipynb):

  * per class Y in {0, 1}: distance(group 0, group 1), distance(group 0, all of class), distance(group 1, all of class);
    the reported value is the unweighted mean over the two classes (rows with y == "mean"; per-class rows have y "0"/"1").
  * TV  : per-dimension 50-bin histograms on the bin edges of the first argument, 0.5*L1, averaged over dimensions.
  * FD  : Frechet distance of Gaussian fits (scipy.linalg.sqrtm of S1 S2, real part).
  * MMD : biased squared MMD with RBF kernel, gamma = 1/d. Computed in chunks from block sums of one Gram matrix
          per class (identical to the dense formula up to float rounding; float64 here, float32 in the original).
  * WD  : 1-d Wasserstein distance per principal component, averaged over the first ceil(mean_ckpt n70) PCs,
          where n70 = #components reaching 70 % explained variance (StandardScaler + PCA on that run's features).
          Classes for WD are taken from preds.csv `target` (as calc_wd_df does), for FMs from metadata `Y`.
  * TV / FD / MMD   : on the full feature space (paper Fig 4 / F12, *_correct_pcs_stds.csv).
  * TV_pc / FD_pc / MMD_pc : same functions on the WD principal components (*_reduced_mmdfd.csv, Fig F13).

Command line (Slurm):
    python src/utils/tidy_distances.py <setting ...|all> [--attrs A B] [--max-ckpts N] [--workers W] [--tag T]
    python src/utils/tidy_distances.py validate        # rebuild processed_results/tidy/distances_validation.csv
    python src/utils/tidy_distances.py list            # list the distance settings
(run as a script, not `-m src.utils...`, to avoid src/utils/__init__.py)
Outputs: processed_results/tidy/distances_<dataset>_<model>_<regime>.parquet,
         processed_results/tidy/distances_feature_checks_<dataset>_<model>_<regime>.csv (frozen-backbone check),
         processed_results/tidy/distances_validation.csv.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

# BLAS threads = allotted CPUs. Unset, OpenBLAS uses every core of the node (24 on login nodes with a ~2-CPU quota),
# which made sqrtm ~20x slower. Precedence: SLURM_CPUS_PER_TASK, OMP_NUM_THREADS, min(affinity, 4).
_NCPU = (os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("OMP_NUM_THREADS")
         or str(min(4, len(os.sched_getaffinity(0)))))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, _NCPU)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import linalg  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402

# importing src.utils.* runs src/utils/__init__.py (lightning/hydra; very slow on login nodes) -> import directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tidy_utils import (REPO, SETTINGS, TIDY_DIR, normalise_attr, save_table, select_setting_runs,  # noqa: E402
                        setting_candidates)

COMPARISONS = ("g0_vs_g1", "g0_vs_all", "g1_vs_all")
FULL_METRICS = ("TV", "FD", "MMD")
PC_METRICS = ("WD", "TV_pc", "FD_pc", "MMD_pc")


# ======================================================================================
# 1. Distance functions (copied from src/utils/distance_utils.py; MMD made chunked)
# ======================================================================================


TVD_FALLBACK_DIMS = [0]  # number of (dimension x call) cases that needed the near-constant fallback


def compute_tvd(X, Y, bins=50):
    """Histogram TV distance averaged over feature dimensions (verbatim from distance_utils.compute_tvd).
    Bin edges come from X; Y values outside X's range are dropped."""
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    tvds = []
    for d in range(X.shape[1]):
        try:
            x_hist, bin_edges = np.histogram(X[:, d], bins=bins, density=True)
        except ValueError:
            # Near-constant dimension (range too small for 50 float bins; happens with the
            # BN-drifted MIMIC LLRT features). Treat it like numpy treats an exactly constant
            # array: bins over (min - 0.5, max + 0.5). Counted in TVD_FALLBACK_DIMS.
            TVD_FALLBACK_DIMS[0] += 1
            lo, hi = float(np.min(X[:, d])), float(np.max(X[:, d]))
            x_hist, bin_edges = np.histogram(X[:, d], bins=bins, range=(lo - 0.5, hi + 0.5), density=True)
        y_hist, _ = np.histogram(Y[:, d], bins=bin_edges, density=True)
        x_hist = x_hist / np.sum(x_hist)
        y_hist = y_hist / np.sum(y_hist)
        tvds.append(0.5 * np.sum(np.abs(x_hist - y_hist)))
    return np.mean(tvds)


def gaussian_moments(X):
    """Mean / covariance exactly as compute_frechet_distance computes them."""
    return np.mean(X, axis=0), np.cov(X, rowvar=False)


def frechet_from_moments(mu1, sigma1, mu2, sigma2):
    """Body of distance_utils.compute_frechet_distance, taking precomputed moments."""
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)


def compute_frechet_distance(X, Y):
    """Frechet distance between Gaussian fits of X and Y (as distance_utils)."""
    return frechet_from_moments(*gaussian_moments(X), *gaussian_moments(Y))


def rbf_kernel(x, y, gamma=None):
    """Dense RBF kernel (verbatim from distance_utils; used only for tests)."""
    if gamma is None:
        gamma = 1.0 / x.shape[1]
    x_norm = np.sum(x ** 2, axis=1).reshape(-1, 1)
    y_norm = np.sum(y ** 2, axis=1).reshape(1, -1)
    dist = x_norm + y_norm - 2 * np.dot(x, y.T)
    return np.exp(-gamma * dist)


def compute_mmd_dense(X, Y, gamma=None):
    """Dense squared MMD (verbatim distance_utils.compute_mmd); O(n^2) memory, tests only."""
    return rbf_kernel(X, X, gamma).mean() + rbf_kernel(Y, Y, gamma).mean() - 2 * rbf_kernel(X, Y, gamma).mean()


def kernel_block_sums(X, masks, gamma, chunk=2048):
    """S[a, b] = sum_{i in mask a, j in mask b} k(x_i, x_j) for an RBF kernel, without the n x n matrix.

    X: (n, d); masks: (n, m) boolean. Rows are processed in chunks of `chunk` (memory chunk * n * 8 bytes)."""
    X = np.asarray(X, dtype=np.float64)
    M = np.asarray(masks, dtype=np.float64)
    sq = np.einsum("ij,ij->i", X, X)
    S = np.zeros((M.shape[1], M.shape[1]))
    for i in range(0, len(X), chunk):
        Xi = X[i:i + chunk]
        D = sq[i:i + chunk, None] + sq[None, :] - 2.0 * (Xi @ X.T)
        np.multiply(D, -gamma, out=D)
        np.exp(D, out=D)
        S += M[i:i + chunk].T @ (D @ M)
    return S


def mmd_from_block_sums(S, counts, a, b):
    """Biased squared MMD between sample sets a and b (indices into S) = dense compute_mmd value."""
    na, nb = counts[a], counts[b]
    with np.errstate(invalid="ignore", divide="ignore"):
        return S[a, a] / na ** 2 + S[b, b] / nb ** 2 - 2 * S[a, b] / (na * nb)


def compute_mmd(X, Y, gamma=None, chunk=2048):
    """Chunked squared MMD, same value as compute_mmd_dense (gamma defaults to 1/d as in the original)."""
    if gamma is None:
        gamma = 1.0 / X.shape[1]
    Z = np.concatenate([X, Y])
    m = np.zeros((len(Z), 2), bool)
    m[:len(X), 0] = True
    m[len(X):, 1] = True
    S = kernel_block_sums(Z, m, gamma, chunk)
    return mmd_from_block_sums(S, m.sum(0).astype(float), 0, 1)


def conduct_pca(X, n_pc, svd_solver="full"):
    """StandardScaler + PCA as distance_utils.conduct_pca. svd_solver='full' (exact, deterministic) instead of
    sklearn's 'auto', which picks a randomized solver (random_state=None) for some shapes."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    n_pc = min(n_pc, X.shape[0], X.shape[1])
    scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=n_pc, svd_solver=svd_solver)
    pcs = pca.fit_transform(scaled)
    return pcs, pca.explained_variance_ratio_


def n_components_for_variance(evr, variance_explained=0.7):
    """determine_pca_components: argmax(cumsum >= v) + 1 (=1 if never reached within the computed PCs, as the original)."""
    return int(np.argmax(np.cumsum(evr) >= variance_explained) + 1)


# ======================================================================================
# 2. Per-run distance computation
# ======================================================================================


def _group_masks(y, attr_vals):
    """masks[(c, which)] for which in {'all', 0, 1}; NaN attribute values belong to neither group (as original)."""
    out = {}
    for c in (0, 1):
        cm = y == c
        out[(c, "all")] = cm
        out[(c, 0)] = cm & (attr_vals == 0)
        out[(c, 1)] = cm & (attr_vals == 1)
    return out


_PAIRS = {"g0_vs_g1": (0, 1), "g0_vs_all": (0, "all"), "g1_vs_all": (1, "all")}


def space_distances(X, y, attrs: dict, metrics=("TV", "FD", "MMD"), suffix="", mmd_chunk=2048, log=None):
    """TV / FD / MMD between attribute groups within each class, on features X.

    X: (n, d) array (kept in its dtype, float32 like the original, for TV / FD moments);
    y: (n,) class labels (NaN = unmatched row, excluded); attrs: {attr_code: (n,) array of 0/1/NaN}.
    Returns list of dicts (attr_code, metric, comparison, y, value)."""
    rows = []
    d = X.shape[1]
    masks = {a: _group_masks(y, v) for a, v in attrs.items()}
    # --- MMD: one Gram matrix per class, all groups of all attributes as block sums
    mmd_vals = {}
    if "MMD" in metrics:
        for c in (0, 1):
            cm = y == c
            Xc = X[cm]
            cols, keys = [np.ones(cm.sum(), bool)], [("all",)]
            for a in attrs:
                for g in (0, 1):
                    cols.append(masks[a][(c, g)][cm])
                    keys.append((a, g))
            t = time.time()
            S = kernel_block_sums(Xc, np.stack(cols, 1), 1.0 / d, mmd_chunk)
            if log:
                log(f"    MMD{suffix} class {c}: n={cm.sum()} d={d} block sums {time.time() - t:.1f}s")
            counts = np.stack(cols, 1).sum(0).astype(float)
            kidx = {k: i for i, k in enumerate(keys)}
            for a in attrs:
                for comp, (p, q) in _PAIRS.items():
                    ia = kidx[(a, p)]
                    ib = kidx[("all",)] if q == "all" else kidx[(a, q)]
                    mmd_vals[(a, comp, c)] = mmd_from_block_sums(S, counts, ia, ib)
    # --- FD: cache Gaussian moments per group
    moments = {}

    def mom(key, mask):
        if key not in moments:
            moments[key] = gaussian_moments(X[mask]) if mask.sum() > 1 else None
        return moments[key]

    for a in attrs:
        t = time.time()
        for comp, (p, q) in _PAIRS.items():
            for c in (0, 1):
                mA = masks[a][(c, p)]
                mB = masks[a][(c, q)]
                rec = dict(attr_code=a, comparison=comp, y=str(c))
                if "TV" in metrics:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        rows.append({**rec, "metric": "TV" + suffix, "value": float(compute_tvd(X[mA], X[mB]))})
                if "FD" in metrics:
                    ma = mom((a, c, p), mA)
                    mb = mom(("all", c) if q == "all" else (a, c, q), mB)
                    v = np.nan if ma is None or mb is None else float(frechet_from_moments(*ma, *mb))
                    rows.append({**rec, "metric": "FD" + suffix, "value": v})
                if "MMD" in metrics:
                    rows.append({**rec, "metric": "MMD" + suffix, "value": float(mmd_vals[(a, comp, c)])})
        if log:
            log(f"    {a}{suffix}: TV/FD {time.time() - t:.1f}s (tv fallback dims so far in this process: {TVD_FALLBACK_DIMS[0]})")
    return rows


def wd_distances(P, y_wd, attrs: dict, n_pcs: int):
    """calc_wd_df for one run: per PC, WD per class (mean of the 2 classes), then mean over the first n_pcs PCs.
    Per-class rows are the mean over PCs of the per-class WD."""
    rows = []
    for a, v in attrs.items():
        m = _group_masks(y_wd, v)
        for comp, (p, q) in _PAIRS.items():
            per_class = {}
            for c in (0, 1):
                mA, mB = m[(c, p)], m[(c, q)]
                if mA.sum() == 0 or mB.sum() == 0:   # empty group (original would raise) -> NaN
                    per_class[c] = [np.nan]
                    continue
                per_class[c] = [wasserstein_distance(P[mA, j], P[mB, j]) for j in range(n_pcs)]
            for c in (0, 1):
                rows.append(dict(attr_code=a, comparison=comp, y=str(c), metric="WD",
                                 value=float(np.mean(per_class[c]))))
    return rows


def add_class_means(rows):
    """Add y='mean' rows = np.average([class0, class1], weights=[1, 1]) as calc_distance_df / calc_wd_df."""
    df = pd.DataFrame(rows)
    piv = df.pivot_table(index=["attr_code", "metric", "comparison"], columns="y", values="value",
                         aggfunc="first", dropna=False)
    mean = ((piv["0"] + piv["1"]) / 2).rename("value").reset_index()   # NaN propagates like np.average
    mean["y"] = "mean"
    return pd.concat([df, mean], ignore_index=True)


# ======================================================================================
# 3. Settings: which embeddings / runs, and which target files to validate against
# ======================================================================================


@dataclass
class DistSetting:
    name: str
    dataset: str
    model: str
    regime: str               # 'pretrained' (frozen backbone of the pre-trained ckpt), 'scratch'
    task: str
    source: str               # 'llrt' | 'scratch' | 'fm'
    base: str = ""            # tidy_utils SETTINGS name (llrt / scratch) for metadata + run selection
    attributes: list = field(default_factory=list)
    n_pc_search: int = 40     # n_components used by the notebook for the 70 % search and the PCA
    n_dist_runs: int = 1      # LLRT runs per checkpoint used for distances (MIMIC: >1 because of BN drift)
    n_check_runs: int = 3     # LLRT runs per checkpoint loaded for the frozen-backbone check
    fm_labels: str = ""       # FM: csv with embed_path + metadata
    wd_class_col: str = "target"
    targets: list = field(default_factory=list)   # [(path, space)] space: 'full' | 'pc'

    @property
    def table_name(self):
        return f"distances_{self.dataset}_{self.model}_{self.regime}"


DIST_SETTINGS: dict[str, DistSetting] = {}


def _add(s):
    DIST_SETTINGS[s.name] = s


_PR = "processed_results"
_add(DistSetting("mnist_cnn_pretrained", "mnist", "cnn", "pretrained", "parity", "llrt", "mnist_cnn_llft",
                 n_pc_search=108,
                 targets=[(f"{_PR}/mnist/pretrain_mean_distances_correct_pcs_stds.csv", "full"),
                          (f"{_PR}/mnist/pretrain_mean_distances_correct_pcs_stds_reduced_mmdfd.csv", "pc")]))
_add(DistSetting("mimic_densenet121_pretrained", "mimic", "densenet121", "pretrained", "pleural_effusion", "llrt",
                 "mimic_densenet121_llft", n_pc_search=40, n_dist_runs=3,
                 targets=[(f"{_PR}/mimic/densenet/pleural_effusion/pretrain_mean_distances_correct_pcs_stds.csv", "full"),
                          (f"{_PR}/mimic/densenet/pleural_effusion/pretrain_mean_distances_correct_pcs_stds_reduced_mmdfd.csv", "pc")]))
_add(DistSetting("ham_vitb16_pretrained", "ham", "vitb16", "pretrained", "lesion", "llrt", "ham_vitb16_llft",
                 n_pc_search=700,
                 targets=[(f"{_PR}/ham/vit/pretrain_mean_distances_correct_pcs_stds.csv", "full"),
                          (f"{_PR}/ham/vit/pretrain_mean_distances_correct_pcs_stds_reduced_mmdfd.csv", "pc")]))
_add(DistSetting("civilcomments_bert_pretrained", "civilcomments", "bert", "pretrained", "toxicity", "llrt",
                 "civilcomments_bert_llft", n_pc_search=40,
                 targets=[(f"{_PR}/civilcomments/bert/pretrain_mean_distances_correct_pcs_stds.csv", "full"),
                          (f"{_PR}/civilcomments/bert/pretrain_mean_distances_correct_pcs_stds_reduced_mmdfd.csv", "pc")]))
# scratch models trained at natural proportions (Random_binary 50 %, scratch lr); split seed acts as pretrain_seed
_add(DistSetting("mimic_densenet121_scratch", "mimic", "densenet121", "scratch", "pleural_effusion", "scratch",
                 "mimic_densenet121_scratch", n_pc_search=40,
                 targets=[(f"{_PR}/mimic/densenet/pleural_effusion/scratch_mean_distances.csv", "pc"),
                          (f"{_PR}/mimic/densenet/pleural_effusion/scratch_mean_distances_no_dr.csv", "full")]))
_add(DistSetting("ham_vitb16_scratch", "ham", "vitb16", "scratch", "lesion", "scratch", "ham_vitb16_scratch",
                 n_pc_search=700,
                 targets=[(f"{_PR}/ham/vit/scratch_mean_distances.csv", "pc"),
                          (f"{_PR}/ham/vit/scratch_mean_distances_nodr.csv", "full")]))
_add(DistSetting("civilcomments_bert_scratch", "civilcomments", "bert", "scratch", "toxicity", "scratch",
                 "civilcomments_bert_scratch", n_pc_search=40,
                 targets=[(f"{_PR}/civilcomments/bert/scratch_mean_distances.csv", "pc")]))
# foundation models: one pre-trained model, embeddings per image (embed_path) of the filtered test set (2,881)
_add(DistSetting("mimic_chexagent_pretrained", "mimic", "chexagent", "pretrained", "pleural_effusion", "fm",
                 attributes=["ViewPosition_binary", "PatientOrientationCodeSequence_CodeMeaning_binary",
                             "PerformedProcedureStepDescription_binary", "Support_Devices_binary", "Gender_binary",
                             "Insurance_binary", "Language_binary", "Marital_Status_binary", "Race_cat_binary",
                             "Age_binary", "Random_binary"],
                 n_pc_search=50, fm_labels="data/MIMICFM/test_labels.csv", wd_class_col="Y",
                 targets=[(f"{_PR}/fmmimic/pretrain_mean_distances_correct_pcs_stds_reduced_mmdfd.csv", "pc")]))
_add(DistSetting("mimic_raddino_pretrained", "mimic", "raddino", "pretrained", "pleural_effusion", "fm",
                 attributes=DIST_SETTINGS["mimic_chexagent_pretrained"].attributes,
                 n_pc_search=200, fm_labels="data/MIMICFM2_Small/test_labels.csv", wd_class_col="Y",
                 targets=[(f"{_PR}/fmmimic2/pretrain_mean_distances_correct_pcs_stds.csv", "full"),
                          (f"{_PR}/fmmimic2/pretrain_mean_distances_correct_pcs_stds_reduced_mmdfd.csv", "pc")]))


def _attrs_of(ds: DistSetting):
    return ds.attributes or SETTINGS[ds.base].attributes


def _preferred_cells(attrs):
    """LLRT runs to use per checkpoint, in order of preference: natural proportions first (Random_binary 50 %),
    then the two extreme allocations of the first real attribute (largest BatchNorm drift for MIMIC)."""
    first = [a for a in attrs if a != "Random_binary"][0]
    return [("Random_binary", 50, 42), (first, 0, 42), (first, 100, 42)]


def plan_runs(ds: DistSetting, index: pd.DataFrame) -> pd.DataFrame:
    """Runs (rows of the run index) to load, with columns pretrain_seed, role ('dist' or 'check'), rank."""
    s = SETTINGS[ds.base]
    sel = select_setting_runs(index, s)
    sel = sel[sel["selected"] & sel["has_features"].fillna(False).astype(bool)].copy()
    out = []
    if ds.source == "scratch":
        sel = sel[(sel["attr_code"] == "Random_binary") & (sel["prop"] == 50)].sort_values("split_seed")
        for rank, (_, r) in enumerate(sel.iterrows()):
            out.append({**r.to_dict(), "pretrain_seed": str(int(r["split_seed"])), "role": "dist", "rank": 0})
        return pd.DataFrame(out)
    pref = _preferred_cells(s.attributes)
    n_load = max(ds.n_dist_runs, ds.n_check_runs)
    for ck, g in sel.groupby("ckpt_id"):
        g = g.sort_values(["attr_code", "prop", "split_seed"])
        chosen = []
        for a, p, sd in pref:
            m = g[(g["attr_code"] == a) & (g["prop"] == p) & (g["split_seed"] == sd)]
            if len(m):
                chosen.append(m.index[0])
        chosen += [i for i in g.index if i not in chosen]
        for rank, i in enumerate(chosen[:n_load]):
            r = g.loc[i].to_dict()
            out.append({**r, "pretrain_seed": ck, "role": "dist" if rank < ds.n_dist_runs else "check", "rank": rank})
    return pd.DataFrame(out)


# ======================================================================================
# 4. Loading embeddings
# ======================================================================================


def _read_meta(path, id_col, cols):
    head = pd.read_csv(os.path.join(REPO, path), nrows=0).columns
    use = [c for c in dict.fromkeys([id_col, "Y"] + list(cols)) if c in head]
    m = pd.read_csv(os.path.join(REPO, path), usecols=use)
    return m.rename(columns={id_col: "id"}) if id_col != "id" else m


def load_llrt_run(run_dir, meta: pd.DataFrame):
    """features.pt (float32) + preds.csv left-merged with test metadata on id (as the notebooks)."""
    import torch
    F = torch.load(os.path.join(REPO, run_dir, "features.pt"), map_location="cpu")
    F = F.float().numpy() if hasattr(F, "numpy") else np.asarray(F, dtype=np.float32)
    preds = pd.read_csv(os.path.join(REPO, run_dir, "preds.csv"))
    merged = preds.merge(meta, on="id", how="left")
    if len(merged) != len(F) or len(merged) != len(preds):
        raise ValueError(f"{run_dir}: {len(F)} feature rows, {len(preds)} preds, {len(merged)} merged rows")
    return F, merged


def load_fm(labels_csv, attrs):
    import torch
    meta = pd.read_csv(os.path.join(REPO, labels_csv))
    F = torch.stack([torch.load(p, map_location="cpu") for p in meta["embed_path"]]).float().numpy()
    return F, meta[["dicom_id", "Y"] + [a for a in attrs if a in meta.columns]].rename(columns={"dicom_id": "id"})


# ======================================================================================
# 5. Driver
# ======================================================================================


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def first_pass(job):
    """Worker: load one run, PCA (70 % search), full-space metrics. Returns everything needed for pass 2."""
    threads = job.get("threads")
    if threads:   # only BLAS: limiting torch's libgomp via threadpoolctl segfaulted in tests
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=threads, user_api="blas")
    t0 = time.time()
    attrs = job["attrs"]
    if job["kind"] == "fm":
        F, df = load_fm(job["fm_labels"], attrs)
    else:
        meta = _read_meta(job["meta_path"], job["id_col"], attrs)
        F, df = load_llrt_run(job["run_dir"], meta)
    t_load = time.time() - t0
    y = df["Y"].to_numpy(dtype=float)
    av = {a: df[a].to_numpy(dtype=float) for a in attrs}
    rows = []
    if job["do_full"]:
        rows = space_distances(F, y, av, FULL_METRICS, log=_log if job.get("verbose") else None)
    t1 = time.time()
    P, evr = conduct_pca(F, job["n_pc_search"])
    n70 = n_components_for_variance(evr, 0.7)
    wd_col = job["wd_class_col"] if job["wd_class_col"] in df.columns else "Y"
    info = dict(n_rows=len(df), n_unmatched=int(np.isnan(y).sum()), d=F.shape[1],
                target_eq_Y=float((df["target"] == df["Y"]).mean()) if "target" in df.columns else np.nan,
                t_load=t_load, t_full=t1 - t0 - t_load, t_pca=time.time() - t1, n70=n70)
    counts = {}   # (attr, y) -> (n_g0, n_g1); y='mean' -> totals over both classes (rows with Y missing excluded)
    for a in attrs:
        for c, cm in (("0", y == 0), ("1", y == 1), ("mean", (y == 0) | (y == 1))):
            counts[(a, c)] = (int((cm & (av[a] == 0)).sum()), int((cm & (av[a] == 1)).sum()))
    return dict(job=job, rows=rows, P=P.astype(np.float32, copy=False), evr=evr, info=info, y=y,
                y_wd=df[wd_col].to_numpy(dtype=float), av=av, counts=counts)


def _feature_check(ds, plan, meta):
    """Compare features.pt across the loaded LLRT runs of each checkpoint (aligned by id)."""
    out = []
    for ck, g in plan.groupby("pretrain_seed"):
        g = g.sort_values("rank")
        ref_F, ref_df = load_llrt_run(g.iloc[0]["run_dir"], meta)
        ref_pos = pd.Series(np.arange(len(ref_df)), index=ref_df["id"])
        for _, r in g.iloc[1:].iterrows():
            F, df = load_llrt_run(r["run_dir"], meta)
            pos = ref_pos.reindex(df["id"]).to_numpy()
            ok = ~np.isnan(pos)
            A, B = ref_F[pos[ok].astype(int)], F[ok]
            diff = np.abs(A.astype(np.float64) - B)
            out.append(dict(setting=ds.name, pretrain_seed=ck, ref_run=g.iloc[0]["run_dir"], other_run=r["run_dir"],
                            n_rows=len(df), n_matched_ids=int(ok.sum()), same_row_order=bool(
                                (df["id"].to_numpy() == ref_df["id"].to_numpy()).all()) if len(df) == len(ref_df) else False,
                            bit_identical=bool(np.array_equal(A, B)), max_abs_diff=float(diff.max()),
                            mean_abs_diff=float(diff.mean()), mean_abs_feature=float(np.abs(A).mean()),
                            rel_fro_diff=float(np.linalg.norm(A - B) / np.linalg.norm(A))))
            _log(f"  check {ck}: {r['run_dir']} identical={out[-1]['bit_identical']} max|diff|={out[-1]['max_abs_diff']:.3g}")
    return pd.DataFrame(out)


def run_setting(name, attrs=None, max_ckpts=None, workers=None, tag="", check=True, verbose=True,
                dist_runs=None, plan_only=False):
    ds = DIST_SETTINGS[name]
    if dist_runs:
        from dataclasses import replace
        ds = replace(ds, n_dist_runs=dist_runs, n_check_runs=max(ds.n_check_runs, dist_runs))
    all_attrs = list(attrs or _attrs_of(ds))
    t_start = time.time()
    cpus = int(_NCPU)
    if ds.source == "fm":
        plan = pd.DataFrame([dict(pretrain_seed="", role="dist", rank=0, run_dir=ds.fm_labels)])
        jobs = [dict(kind="fm", fm_labels=ds.fm_labels)]
        meta_path, id_col = ds.fm_labels, "dicom_id"
    else:
        index = pd.read_csv(os.path.join(TIDY_DIR, "run_index.csv.gz"), low_memory=False)
        plan = plan_runs(ds, index)
        if max_ckpts:
            keep = sorted(plan["pretrain_seed"].unique())[:max_ckpts]
            plan = plan[plan["pretrain_seed"].isin(keep)]
        s = SETTINGS[ds.base]
        meta_path, id_col = s.test_metadata, s.id_col
        jobs = [dict(kind="llrt", run_dir=r["run_dir"]) for _, r in plan[plan["role"] == "dist"].iterrows()]
    dist_plan = plan[plan["role"] == "dist"].reset_index(drop=True)
    _log(f"{name}: {len(dist_plan)} embedding sets for distances; ckpts {sorted(dist_plan['pretrain_seed'].unique())}")
    if plan_only:
        show = [c for c in ("pretrain_seed", "role", "rank", "run_dir", "attr_code", "prop", "split_seed") if c in plan]
        print(plan[show].to_string())
        return plan
    workers = max(1, min(workers or cpus, len(jobs)))
    for j in jobs:
        j.update(attrs=all_attrs, meta_path=meta_path, id_col=id_col, n_pc_search=ds.n_pc_search,
                 wd_class_col=ds.wd_class_col, do_full=True, verbose=verbose,
                 threads=max(1, cpus // workers) if workers > 1 else None)
    if workers == 1:
        results = [first_pass(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(first_pass, jobs))
    for r, (_, p) in zip(results, dist_plan.iterrows()):
        r["pretrain_seed"], r["run_dir"] = p["pretrain_seed"], p["run_dir"]
        _log(f"  pass1 {p['pretrain_seed']} {p['run_dir']}: {r['info']}")
    # number of PCs: ceil(mean over checkpoints of n70) (checkpoint n70 = mean over its runs)
    n70 = pd.DataFrame([(r["pretrain_seed"], r["info"]["n70"]) for r in results], columns=["ck", "n70"])
    n_pcs = math.ceil(n70.groupby("ck")["n70"].mean().mean())
    _log(f"  n70 per run {n70['n70'].tolist()} -> n_pcs = {n_pcs}")
    frames = []
    for r in results:
        P = r["P"][:, :n_pcs]
        rows = list(r["rows"])
        rows += wd_distances(P, r["y_wd"], r["av"], n_pcs)
        rows += space_distances(P, r["y"], r["av"], FULL_METRICS, suffix="_pc")
        df = add_class_means(rows)
        df["pretrain_seed"] = r["pretrain_seed"]
        df["source"] = r["run_dir"]
        df["feature_space"] = np.where(df["metric"].isin(PC_METRICS), "pc", "full")
        df["n_dims"] = np.where(df["feature_space"] == "pc", n_pcs, r["info"]["d"])
        df["n_pcs"] = n_pcs
        df["n70_run"] = r["info"]["n70"]
        df["n_g0"] = [r["counts"][(a, c)][0] for a, c in zip(df["attr_code"], df["y"])]
        df["n_g1"] = [r["counts"][(a, c)][1] for a, c in zip(df["attr_code"], df["y"])]
        df["n_unmatched_ids"] = r["info"]["n_unmatched"]
        df["target_eq_Y"] = r["info"]["target_eq_Y"]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    n_runs = out.groupby("pretrain_seed")["source"].transform("nunique")
    out["is_ckpt_value"] = n_runs == 1
    if (n_runs > 1).any():   # MIMIC: checkpoint value = mean over its LLRT runs
        keys = ["pretrain_seed", "attr_code", "metric", "comparison", "y"]
        multi = out[n_runs > 1]
        agg = multi.groupby(keys, as_index=False).agg(
            value=("value", "mean"), n_g0=("n_g0", "first"), n_g1=("n_g1", "first"),
            feature_space=("feature_space", "first"), n_dims=("n_dims", "first"), n_pcs=("n_pcs", "first"),
            n70_run=("n70_run", "mean"), n_unmatched_ids=("n_unmatched_ids", "first"),
            target_eq_Y=("target_eq_Y", "mean"), source=("source", lambda x: "mean_over_runs:" + ";".join(sorted(set(x)))))
        agg["is_ckpt_value"] = True
        out = pd.concat([out, agg], ignore_index=True)
    out["dataset"], out["model"], out["regime"], out["task"] = ds.dataset, ds.model, ds.regime, ds.task
    out["attribute"] = out["attr_code"].map(normalise_attr)
    out["embedding_split"] = "test"
    out["setting"] = name
    cols = ["dataset", "model", "regime", "task", "attribute", "pretrain_seed", "embedding_split", "metric",
            "comparison", "value", "y", "n_g0", "n_g1", "source", "is_ckpt_value", "feature_space", "n_dims",
            "n_pcs", "n70_run", "attr_code", "n_unmatched_ids", "target_eq_Y", "setting"]
    out = out[cols].sort_values(["attribute", "metric", "comparison", "y", "pretrain_seed", "source"])
    out_name = ds.table_name + (f"_{tag}" if tag else "")
    path = save_table(out.reset_index(drop=True), out_name)
    _log(f"  wrote {path} ({len(out)} rows) in {time.time() - t_start:.0f}s")
    if check and ds.source == "llrt":
        meta = _read_meta(meta_path, id_col, all_attrs)
        fc = _feature_check(ds, plan, meta)
        if len(fc):
            fc.to_csv(os.path.join(TIDY_DIR, f"distances_feature_checks_{ds.dataset}_{ds.model}_{ds.regime}"
                                   + (f"_{tag}" if tag else "") + ".csv"), index=False)
    return out


# ======================================================================================
# 6. Validation against the paper's mean/std files
# ======================================================================================

_TARGET_METRIC = {"WD": "WD", "FD": "FD", "FID": "FD", "MMD": "MMD", "TVD": "TV"}


def _parse_target(path):
    t = pd.read_csv(os.path.join(REPO, path), index_col=0)
    rows = []
    for col in t.columns:
        if not col.endswith("_mean"):
            continue
        base = col[:-len("_mean")]
        m, comp = base.split("_", 1)
        if m not in _TARGET_METRIC or comp not in COMPARISONS:
            continue
        for attr, v in t[col].items():
            std = t.loc[attr, base + "_std"] if base + "_std" in t.columns else np.nan
            mmd_col = f"MMD_{comp}_mean"
            suspect = (m not in ("MMD",) and comp != "g0_vs_g1" and mmd_col in t.columns
                       and np.isfinite(v) and np.isclose(v, t.loc[attr, mmd_col], rtol=1e-12, atol=0))
            rows.append(dict(attribute=attr, target_metric=m, comparison=comp, target_column=col,
                             target_mean=v, target_std=std, target_equals_mmd_column=bool(suspect)))
    return pd.DataFrame(rows)


def validate(out_path=os.path.join(TIDY_DIR, "distances_validation.csv")):
    recs = []
    for ds in DIST_SETTINGS.values():
        p = os.path.join(TIDY_DIR, ds.table_name + ".parquet")
        if not os.path.isfile(p):
            continue
        d = pd.read_parquet(p)
        d = d[d["is_ckpt_value"] & (d["y"] == "mean")]
        agg = d.groupby(["attribute", "metric", "comparison"])["value"].agg(
            recomputed_mean="mean", recomputed_std=lambda x: float(np.std(x, ddof=0)), n_ckpts="count").reset_index()
        for path, space in ds.targets:
            if not os.path.isfile(os.path.join(REPO, path)):
                continue
            t = _parse_target(path)
            t["metric"] = [(_TARGET_METRIC[m] + ("_pc" if space == "pc" and m != "WD" else ""))
                           for m in t["target_metric"]]
            v = t.merge(agg, on=["attribute", "metric", "comparison"], how="left")
            v["dataset"], v["model"], v["regime"], v["target_file"], v["setting"] = (
                ds.dataset, ds.model, ds.regime, path, ds.name)
            recs.append(v)
    if not recs:
        return None
    v = pd.concat(recs, ignore_index=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        v["rel_diff"] = (v["recomputed_mean"] - v["target_mean"]).abs() / v["target_mean"].abs()
        v["rel_diff_std"] = (v["recomputed_std"] - v["target_std"]).abs() / v["target_std"].abs()
    v["note"] = np.where(v["target_equals_mmd_column"], "target value equals MMD column (known bug); ignore", "")
    cols = ["dataset", "model", "regime", "attribute", "metric", "comparison", "target_file", "target_mean",
            "recomputed_mean", "target_std", "recomputed_std", "rel_diff", "rel_diff_std", "n_ckpts",
            "target_column", "note", "setting"]
    v = v[cols]
    tmp = out_path + f".tmp{os.getpid()}"
    v.to_csv(tmp, index=False)
    os.replace(tmp, out_path)
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("settings", nargs="+", help="distance setting names, 'all', 'validate' or 'list'")
    ap.add_argument("--attrs", nargs="*", default=None, help="subset of attribute codes (tests)")
    ap.add_argument("--max-ckpts", type=int, default=None, help="only the first N checkpoints (tests)")
    ap.add_argument("--workers", type=int, default=None, help="parallel runs (default: #CPUs)")
    ap.add_argument("--tag", default="", help="suffix for output names (tests); tagged outputs are not validated")
    ap.add_argument("--no-check", action="store_true", help="skip the features.pt identity check")
    ap.add_argument("--dist-runs", type=int, default=None, help="override LLRT runs per checkpoint (tests)")
    ap.add_argument("--plan-only", action="store_true", help="only print which runs would be used")
    a = ap.parse_args(argv)
    if a.settings == ["list"]:
        for n, s in DIST_SETTINGS.items():
            print(n, s.source, s.base, s.targets)
        return
    if a.settings != ["validate"]:
        names = list(DIST_SETTINGS) if a.settings == ["all"] else a.settings
        for n in names:
            try:
                run_setting(n, a.attrs, a.max_ckpts, a.workers, a.tag, check=not a.no_check,
                            dist_runs=a.dist_runs, plan_only=a.plan_only)
            except Exception as e:  # keep going with the other settings
                import traceback
                traceback.print_exc()
                _log(f"FAILED {n}: {e!r}")
    if a.plan_only:
        return
    v = validate()
    if v is not None:
        g = v[v["note"] == ""].groupby("setting")["rel_diff"].agg(["count", "median", "max"])
        _log("validation (rel_diff of means, excluding known-bug columns):\n" + g.to_string())


if __name__ == "__main__":
    main()
