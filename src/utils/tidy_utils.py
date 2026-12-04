"""Build tidy per-run tables (one row per run x evaluated group) from raw hydra run folders.

Everything here only *reads* the existing logs/ and data/ folders.

Main entry points
-----------------
scan_run_index(logs_dir)            -> one row per run folder with the hydra config fields we need
SETTINGS                            -> definition of every paper setting (which runs belong to it)
select_setting_runs(index, setting) -> runs of one setting, deduplicated to one run per
                                       (pretrain checkpoint x split seed x allocation) cell
runs_table_for_setting(...)         -> tidy runs table (one row per run x eval group)

Command line (used by the Slurm job):
    python -m src.utils.tidy_utils index            # writes processed_results/tidy/run_index.csv.gz
    python -m src.utils.tidy_utils runs [setting..] # writes processed_results/tidy/runs_*.parquet
"""
from __future__ import annotations

import os
import re
import sys
import glob
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import yaml

try:  # fast YAML parser if libyaml is available
    _YamlLoader = yaml.CSafeLoader
except AttributeError:  # pragma: no cover
    _YamlLoader = yaml.SafeLoader

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TIDY_DIR = os.path.join(REPO, "processed_results", "tidy")
LOGS_DIR = os.path.join(REPO, "logs")

# --------------------------------------------------------------------------------------
# 1. Run index
# --------------------------------------------------------------------------------------

_ALLOC_RE = re.compile(r"^(?P<family>.+?)_alloc_(?P<attr>.+)_(?P<prop>\d+)$")
_SPLIT_RE = re.compile(r"train_(?P<prop>\d+)_(?P<seed>\d+)\.csv")


def _get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def read_run_config(run_dir: str) -> dict:
    """Return the fields of one hydra run we need for the index."""
    cfg_path = os.path.join(run_dir, ".hydra", "config.yaml")
    rec = {"run_dir": os.path.relpath(run_dir, REPO)}
    try:
        with open(cfg_path) as f:
            cfg = yaml.load(f, Loader=_YamlLoader)
    except Exception as e:  # missing / broken config
        rec["config_error"] = repr(e)[:200]
        return rec
    rec.update(
        task_name=cfg.get("task_name"),
        seed=cfg.get("seed"),
        ckpt_path=cfg.get("ckpt_path"),
        train_data_path=_get(cfg, "data", "train_data_path"),
        val_data_path=_get(cfg, "data", "val_data_path"),
        test_data_path=_get(cfg, "data", "test_data_path"),
        data_target=_get(cfg, "data", "_target_"),
        model_target=_get(cfg, "model", "_target_"),
        net_target=_get(cfg, "model", "net", "_target_"),
        freeze_backbone=_get(cfg, "model", "net", "freeze_backbone"),
        lr=_get(cfg, "model", "optimizer", "lr"),
        weight_decay=_get(cfg, "model", "optimizer", "weight_decay"),
        batch_size=_get(cfg, "data", "batch_size"),
        tags=",".join(map(str, cfg.get("tags") or [])),
    )
    # regularisation / extra model kwargs that differ between settings
    model_cfg = cfg.get("model") or {}
    for k in ("reg_lambda", "lambda_tv", "tv_lambda", "reg_weight", "lambda_reg"):
        if k in model_cfg:
            rec["reg_" + k] = model_cfg[k]
    for fn in ("preds.csv", "features.pt"):
        p = os.path.join(run_dir, fn)
        rec["has_" + fn.split(".")[0]] = os.path.isfile(p)
        if fn == "preds.csv" and rec["has_preds"]:
            st = os.stat(p)
            rec["preds_mtime"] = st.st_mtime
            rec["preds_size"] = st.st_size
    return rec


def scan_run_index(logs_dir: str = LOGS_DIR, pattern: str = "*") -> pd.DataFrame:
    """Scan logs/<experiment>/runs/<run>/ and return one row per run folder."""
    rows = []
    for exp_dir in sorted(glob.glob(os.path.join(logs_dir, pattern))):
        runs_dir = os.path.join(exp_dir, "runs")
        if not os.path.isdir(runs_dir):
            continue
        exp = os.path.basename(exp_dir)
        # os.listdir order is what the original analysis used (first 9 kept) -> record it
        for listdir_rank, run in enumerate(os.listdir(runs_dir)):
            rec = read_run_config(os.path.join(runs_dir, run))
            rec["experiment"] = exp
            rec["run_name"] = run
            rec["listdir_rank"] = listdir_rank
            rows.append(rec)
    df = pd.DataFrame(rows)
    parsed = df["experiment"].str.extract(_ALLOC_RE)
    df["family"] = parsed["family"]
    df["attr_code"] = parsed["attr"]
    df["prop"] = pd.to_numeric(parsed["prop"], errors="coerce")
    split = df["train_data_path"].fillna("").str.extract(_SPLIT_RE)
    df["split_seed"] = pd.to_numeric(split["seed"], errors="coerce")
    df["train_prop"] = pd.to_numeric(split["prop"], errors="coerce")
    df["ckpt_id"] = df["ckpt_path"].fillna("").map(ckpt_id_from_path)
    return df


def ckpt_id_from_path(p: str) -> str:
    """'.../alloc_baseline_pretrain/runs/2025-09-04_09-14-49-654005/checkpoints/epoch_003.ckpt'
    -> '2025-09-04_09-14-49-654005'. Empty string when training from scratch / FM."""
    if not p:
        return ""
    m = re.search(r"runs/([^/]+)/checkpoints", p)
    if m:
        return m.group(1)
    return os.path.basename(p)


# --------------------------------------------------------------------------------------
# 2. Settings
# --------------------------------------------------------------------------------------


@dataclass
class Setting:
    name: str                      # e.g. mimic_densenet121_llft
    dataset: str
    model: str
    regime: str
    task: str
    family: object                 # experiment prefix before '_alloc_' (str or list of str)
    attributes: list               # attribute codes as in the folder names
    test_metadata: str             # csv with test metadata (relative to repo)
    id_col: str                    # column in test metadata matching preds.csv 'id'
    lr: Optional[float] = None     # required learning rate (None = any)
    data_substr: list = field(default_factory=list)  # substrings that must be in train_data_path
    extra_filter: Optional[str] = None  # pandas query string on the run index
    expected_per_alloc: int = 9
    K: Optional[int] = None
    notes: str = ""
    variant: str = ""              # '' for the paper setting; e.g. 'llrtfamily' for alternatives
    cell_keys: tuple = ("family", "attr_code", "prop", "ckpt_id", "split_seed")  # one run per cell

    @property
    def families(self):
        return [self.family] if isinstance(self.family, str) else list(self.family)

    @property
    def table_name(self):
        base = f"{self.dataset}_{self.model}_{self.regime}"
        return base + (f"_{self.variant}" if self.variant else "")


MIMIC_ATTRS = ["ViewPosition_binary", "PatientOrientationCodeSequence_CodeMeaning_binary",
               "PerformedProcedureStepDescription_binary", "Support_Devices_binary",
               "Gender_binary", "Insurance_binary", "Language_binary", "Marital_Status_binary",
               "Race_cat_binary", "Age_binary", "Random_binary"]
HAM_ATTRS = ["Sex_binary", "Age_binary", "Dataset_binary", "Localization_binary", "Random_binary"]
CIVIL_ATTRS = ["Gender_binary", "Orientation_binary", "Religion_binary", "Race_binary",
               "Year_binary", "Random_binary"]
MNIST_ATTRS = ["S", "A", "Random_binary"]

_MIMIC_TEST = "data/MIMIC/Pleural_Effusion/test_labels.csv.gz"

# Filled in / checked against the run index in final_notebooks_v2/00_build_tidy_tables.ipynb.
SETTINGS: dict[str, Setting] = {}


def _add(s: Setting):
    SETTINGS[s.name] = s


_add(Setting("mnist_cnn_llft", "mnist", "cnn", "llft", "parity", "llrt", MNIST_ATTRS,
             "data/MNIST/parity/test_labels.csv", "image_index", lr=0.001587, data_substr=["parity"]))
_add(Setting("mimic_densenet121_llft", "mimic", "densenet121", "llft", "pleural_effusion", "llrt",
             MIMIC_ATTRS, _MIMIC_TEST, "dicom_id", lr=0.0006, data_substr=["Pleural_Effusion"]))
_add(Setting("mimic_densenet121_fullft", "mimic", "densenet121", "fullft", "pleural_effusion", "finetune",
             MIMIC_ATTRS, _MIMIC_TEST, "dicom_id", lr=0.000158, data_substr=["Pleural_Effusion"]))
_add(Setting("mimic_densenet121_scratch", "mimic", "densenet121", "scratch", "pleural_effusion", "scratch",
             MIMIC_ATTRS, _MIMIC_TEST, "dicom_id", lr=0.000158, data_substr=["Pleural_Effusion"],
             expected_per_alloc=3))
_add(Setting("ham_vitb16_llft", "ham", "vitb16", "llft", "lesion", "llrt_val_acc", HAM_ATTRS,
             "data/HAM10000/test_labels.csv", "image_id", lr=0.00012, data_substr=["HAM"]))
_add(Setting("ham_vitb16_fullft", "ham", "vitb16", "fullft", "lesion", "finetune", HAM_ATTRS,
             "data/HAM10000/test_labels.csv", "image_id", lr=0.000065, data_substr=["HAM"]))
_add(Setting("ham_vitb16_scratch", "ham", "vitb16", "scratch", "lesion", "scratch", HAM_ATTRS,
             "data/HAM10000/test_labels.csv", "image_id", lr=0.000065, data_substr=["HAM"],
             expected_per_alloc=3))
_add(Setting("civilcomments_bert_llft", "civilcomments", "bert", "llft", "toxicity", "llrt_val_acc",
             CIVIL_ATTRS, "data/CIVILCOMMENTS/test_labels.csv", "id", lr=0.0006,
             data_substr=["CIVILCOMMENTS"]))
_add(Setting("civilcomments_bert_fullft", "civilcomments", "bert", "fullft", "toxicity", "finetune",
             CIVIL_ATTRS, "data/CIVILCOMMENTS/test_labels.csv", "id", lr=0.000222,
             data_substr=["CIVILCOMMENTS"]))
_add(Setting("civilcomments_bert_scratch", "civilcomments", "bert", "scratch", "toxicity", "scratch",
             CIVIL_ATTRS, "data/CIVILCOMMENTS/test_labels.csv", "id", lr=0.000222,
             data_substr=["CIVILCOMMENTS"], expected_per_alloc=3))
_add(Setting("mnist_cnn_fullft", "mnist", "cnn", "fullft", "parity", "finetune", MNIST_ATTRS,
             "data/MNIST/parity/test_labels.csv", "image_index", lr=0.001587, data_substr=["parity"],
             notes="not in paper"))

# --- foundation models (one pre-trained model; 3 split seeds per allocation) ---
FM_ATTRS = ["ViewPosition_binary", "PerformedProcedureStepDescription_binary", "Age_binary",
            "Race_cat_binary", "Gender_binary"]
_add(Setting("mimic_chexagent_llft", "mimic", "chexagent", "llft", "pleural_effusion", "llrt_small",
             FM_ATTRS, "data/MIMICFM/test_labels.csv", "dicom_id", lr=0.001325,
             data_substr=["MIMICFM_Small"], expected_per_alloc=3,
             notes="preds on unfiltered test set; subgroup metrics on filtered test_labels.csv as in notebook"))
_add(Setting("mimic_raddino_llft", "mimic", "raddino", "llft", "pleural_effusion", "llrt_small",
             FM_ATTRS, "data/MIMICFM2_Small/test_labels.csv", "dicom_id", lr=0.001326,
             data_substr=["MIMICFM2_Small"], expected_per_alloc=3,
             notes="preds on unfiltered test set; subgroup metrics on filtered test_labels.csv as in notebook"))
_add(Setting("mimic_chexagent_peft", "mimic", "chexagent", "peft", "pleural_effusion", "siglip_peft",
             ["ViewPosition_binary", "Gender_binary", "Race_cat_binary", "Age_binary",
              "Marital_Status_binary", "Support_Devices_binary", "Random_binary",
              "PerformedProcedureStepDescription_binary"],
             _MIMIC_TEST, "dicom_id", lr=5e-5, data_substr=["MIMIC"], expected_per_alloc=3))

# --- TV regularisation (one regularised / unregularised pre-training per attribute; 1 split x 3 seeds) ---
REG_ATTRS = ["ViewPosition_binary", "PatientOrientationCodeSequence_CodeMeaning_binary",
             "PerformedProcedureStepDescription_binary", "Support_Devices_binary", "Age_binary"]
_MIMIC_TEST_FILT = "data/MIMIC/Pleural_Effusion/test_labels_pretrain_filtered.csv.gz"
_add(Setting("mimic_densenet121_llftreg", "mimic", "densenet121", "llft_reg", "pleural_effusion",
             ["llrt_reg", "llrt_reg2"], REG_ATTRS, _MIMIC_TEST_FILT, "dicom_id", lr=0.0006,
             data_substr=["Pleural_Effusion"], expected_per_alloc=3,
             notes="notebook: ViewPosition from llrt_reg, others from llrt_reg2 (column family)",
             cell_keys=("family", "attr_code", "prop", "ckpt_id", "split_seed", "seed")))
_add(Setting("mimic_densenet121_llftnoreg", "mimic", "densenet121", "llft_noreg", "pleural_effusion",
             "llrt_no_reg", REG_ATTRS, _MIMIC_TEST_FILT, "dicom_id", lr=0.0006,
             data_substr=["Pleural_Effusion"], expected_per_alloc=3,
             cell_keys=("family", "attr_code", "prop", "ckpt_id", "split_seed", "seed")))

# --- K ablation (MIMIC last-layer FT); default K run is mimic_densenet121_llft ---
for _K in (5000, 10000):
    _add(Setting(f"mimic_densenet121_llft_K{_K}", "mimic", "densenet121", "llft", "pleural_effusion",
                 f"llrt_{_K}", MIMIC_ATTRS, _MIMIC_TEST, "dicom_id", lr=0.0006,
                 data_substr=[f"Pleural_Effusion_{_K}"], K=_K, variant=f"K{_K}"))

# --- alternative last-layer families (to check which one the paper used) ---
_add(Setting("mimic_densenet121_llft_valacc", "mimic", "densenet121", "llft", "pleural_effusion",
             "llrt_val_acc", MIMIC_ATTRS, _MIMIC_TEST, "dicom_id", lr=0.0006,
             data_substr=["Pleural_Effusion"], variant="valacc", notes="alternative family"))
_add(Setting("ham_vitb16_llft_llrtfamily", "ham", "vitb16", "llft", "lesion", "llrt", HAM_ATTRS,
             "data/HAM10000/test_labels.csv", "image_id", lr=0.00012, data_substr=["HAM"],
             variant="llrtfamily", notes="alternative family"))
_add(Setting("civilcomments_bert_llft_llrtfamily", "civilcomments", "bert", "llft", "toxicity", "llrt",
             CIVIL_ATTRS, "data/CIVILCOMMENTS/test_labels.csv", "id", lr=0.0006,
             data_substr=["CIVILCOMMENTS"], variant="llrtfamily", notes="alternative family"))

# fine-tuning budget K = rows of the fine-tuning csv (checked in 00_build_tidy_tables.ipynb)
_DEFAULT_K = {"mnist": 23495, "mimic": 22353, "ham": 2706, "civilcomments": 10406}
for _s in SETTINGS.values():
    if _s.K is None:
        _s.K = 14068 if _s.model in ("chexagent", "raddino") and _s.regime == "llft" else _DEFAULT_K[_s.dataset]


def normalise_attr(code: str) -> str:
    return code[:-len("_binary")] if code.endswith("_binary") else code


def setting_candidates(index: pd.DataFrame, s: Setting) -> pd.DataFrame:
    """All run folders that belong to setting s (before deduplication)."""
    df = index[index["family"].isin(s.families) & index["attr_code"].isin(s.attributes)].copy()
    if s.lr is not None:
        df = df[np.isclose(df["lr"].astype(float), s.lr, rtol=0, atol=1e-12)]
    tdp = df["train_data_path"].fillna("")
    for sub in s.data_substr:
        df = df[tdp.loc[df.index].str.contains(sub, regex=False)]
    # attribute must be in the train path too (as in the original code)
    df = df[[a in p for a, p in zip(df["attr_code"], df["train_data_path"].fillna(""))]]
    if s.extra_filter:
        df = df.query(s.extra_filter)
    return df


def select_setting_runs(index: pd.DataFrame, s: Setting) -> pd.DataFrame:
    """Candidate runs of s with two selection flags:

    in_original_selection: what get_summary_df() in analysis_utils.py kept
        (first `expected_per_alloc` runs in os.listdir order that match lr / data path and have preds.csv).
    selected: deduplicated design, one run per Setting.cell_keys cell (pretrain ckpt x split; + seed for reg), keeping the
        earliest-finished run (by preds.csv mtime) among those with preds.csv.
    """
    df = setting_candidates(index, s)
    df = df.sort_values(["experiment", "listdir_rank"]).copy()
    # original selection: count only qualifying runs with preds, in listdir order
    df["in_original_selection"] = False
    ok = df["has_preds"].fillna(False).astype(bool)
    orig_rank = df[ok].groupby(["family", "experiment"]).cumcount()
    df.loc[orig_rank.index, "in_original_selection"] = (orig_rank < s.expected_per_alloc).values
    # dedupe
    df["selected"] = False
    cell = list(s.cell_keys)
    good = df[ok].sort_values("preds_mtime")
    first = good.groupby(cell, dropna=False).head(1).index
    df.loc[first, "selected"] = True
    df["n_dupes_in_cell"] = df.groupby(cell, dropna=False)["run_dir"].transform("count")
    return df


# --------------------------------------------------------------------------------------
# 3. Metrics from preds.csv
# --------------------------------------------------------------------------------------


def _softmax_pos(l0, l1):
    m = np.maximum(l0, l1)
    e0, e1 = np.exp(l0 - m), np.exp(l1 - m)
    return e1 / (e0 + e1)


def _ce_loss(l0, l1, y):
    """Mean cross-entropy of 2-logit outputs (== torch.nn.CrossEntropyLoss())."""
    m = np.maximum(l0, l1)
    lse = m + np.log(np.exp(l0 - m) + np.exp(l1 - m))
    chosen = np.where(y == 1, l1, l0)
    return float(np.mean(lse - chosen))


def _balanced_acc(y, yhat):
    rec = []
    for c in (0, 1):
        m = y == c
        if m.any():
            rec.append(np.mean(yhat[m] == c))
    return float(np.mean(rec)) if rec else np.nan


def _auc(y, score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, score))


def group_metrics(y, yhat, l0, l1) -> dict:
    return dict(
        n_eval=int(len(y)),
        n_pos=int((y == 1).sum()),
        loss=_ce_loss(l0, l1, y) if len(y) else np.nan,
        acc=float(np.mean(yhat == y)) if len(y) else np.nan,
        balanced_acc=_balanced_acc(y, yhat) if len(y) else np.nan,
        auc=_auc(y, _softmax_pos(l0, l1)) if len(y) else np.nan,
    )


def metrics_one_run(preds: pd.DataFrame, meta: pd.DataFrame, id_col: str, attr_code: str) -> list:
    """Per-group metrics of one run. Mirrors analysis_utils.get_metrics_one_run:
    left-merge of preds on test metadata by id; groups by meta[attr] == 0 / 1."""
    m = preds.merge(meta[[id_col, attr_code]].rename(columns={id_col: "id"}), on="id", how="left")
    y = m["target"].to_numpy()
    yhat = m["prediction"].to_numpy()
    l0 = m["logits_0"].to_numpy(dtype=float)
    l1 = m["logits_1"].to_numpy(dtype=float)
    a = m[attr_code].to_numpy()
    out = []
    for g, mask in (("0", a == 0), ("1", a == 1), ("all", np.ones(len(m), bool))):
        rec = group_metrics(y[mask], yhat[mask], l0[mask], l1[mask])
        rec["eval_group"] = g
        out.append(rec)
    out[-1]["n_unmatched_ids"] = int(m[attr_code].isna().sum())
    return out


def runs_table_for_setting(index: pd.DataFrame, s: Setting, only_flagged: bool = True) -> pd.DataFrame:
    """Tidy runs table for setting s. Computes metrics for every run that is either
    `selected` or `in_original_selection` (or all candidates if only_flagged=False)."""
    sel = select_setting_runs(index, s)
    if only_flagged:
        sel = sel[sel["selected"] | sel["in_original_selection"]]
    meta = pd.read_csv(os.path.join(REPO, s.test_metadata))
    attr_codes = sorted(sel["attr_code"].unique())
    meta = meta[[s.id_col] + [a for a in attr_codes if a in meta.columns]]
    rows = []
    for _, r in sel.iterrows():
        preds = pd.read_csv(os.path.join(REPO, r["run_dir"], "preds.csv"))
        for rec in metrics_one_run(preds, meta, s.id_col, r["attr_code"]):
            rec.update(
                dataset=s.dataset, model=s.model, regime=s.regime, task=s.task,
                attribute=normalise_attr(r["attr_code"]), attr_code=r["attr_code"],
                alpha=r["prop"] / 100.0, K=s.K, pretrain_seed=r["ckpt_id"],
                split_seed=r["split_seed"], seed=r["seed"], family=r["family"], selected=r["selected"],
                in_original_selection=r["in_original_selection"],
                listdir_rank=r["listdir_rank"], source=r["run_dir"],
            )
            rows.append(rec)
    cols = ["dataset", "model", "regime", "task", "attribute", "alpha", "K", "pretrain_seed",
            "split_seed", "eval_group", "n_eval", "loss", "acc", "balanced_acc", "auc", "source",
            "n_pos", "attr_code", "seed", "family", "selected", "in_original_selection", "listdir_rank",
            "n_unmatched_ids"]
    out = pd.DataFrame(rows)
    return out[[c for c in cols if c in out.columns]]


def baseline_subgroup_table(index: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Per-attribute subgroup metrics of the 'base model' used for Fig 3 / Table D7.

    The final notebook (finetuned_alloc_sensitivity.ipynb, get_baseline_subgroup_df) uses the
    scratch models trained at Random_binary 0% (i.e. natural attribute proportions), keeping runs
    with features.pt and the scratch learning rate (alloc_baseline_pretrain no longer exists)."""
    s = SETTINGS[f"{dataset}_{dict(mnist='cnn', mimic='densenet121', ham='vitb16', civilcomments='bert')[dataset]}_scratch"]
    df = setting_candidates(index, s)
    df = df[(df["attr_code"] == "Random_binary") & (df["prop"] == 0) & df["has_features"].fillna(False).astype(bool)
            & df["has_preds"].fillna(False).astype(bool)]
    meta = pd.read_csv(os.path.join(REPO, s.test_metadata))
    attrs = [a for a in s.attributes if a in meta.columns]
    meta = meta[[s.id_col] + attrs]
    rows = []
    for _, r in df.iterrows():
        preds = pd.read_csv(os.path.join(REPO, r["run_dir"], "preds.csv"))
        for a in attrs:
            for rec in metrics_one_run(preds, meta, s.id_col, a):
                rec.update(dataset=s.dataset, model=s.model, regime="scratch_base", task=s.task,
                           attribute=normalise_attr(a), attr_code=a, alpha=np.nan, K=s.K,
                           pretrain_seed="", split_seed=r["split_seed"], seed=r["seed"],
                           family=r["family"], source=r["run_dir"])
                rows.append(rec)
    return pd.DataFrame(rows)


def _build_one(name):
    idx = pd.read_csv(os.path.join(TIDY_DIR, "run_index.csv.gz"), low_memory=False)
    s = SETTINGS[name]
    t = runs_table_for_setting(idx, s)
    p = save_table(t, "runs_" + s.table_name)
    return f"{name}: {len(t)} rows -> {p}"


def _build_baseline(dataset):
    idx = pd.read_csv(os.path.join(TIDY_DIR, "run_index.csv.gz"), low_memory=False)
    t = baseline_subgroup_table(idx, dataset)
    p = save_table(t, f"baseline_subgroup_{dataset}")
    return f"baseline {dataset}: {len(t)} rows -> {p}"


# --------------------------------------------------------------------------------------
# 4. I/O helpers
# --------------------------------------------------------------------------------------


def save_table(df: pd.DataFrame, name: str, out_dir: str = TIDY_DIR) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + ".parquet")
    try:
        df.to_parquet(path, index=False)
    except Exception:  # no pyarrow -> CSV fallback
        path = os.path.join(out_dir, name + ".csv.gz")
        df.to_csv(path, index=False)
    return path


def load_table(name: str, out_dir: str = TIDY_DIR) -> pd.DataFrame:
    p = os.path.join(out_dir, name + ".parquet")
    if os.path.isfile(p):
        return pd.read_parquet(p)
    return pd.read_csv(os.path.join(out_dir, name + ".csv.gz"))


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "index"
    if cmd == "index":
        idx = scan_run_index()
        idx.to_csv(os.path.join(TIDY_DIR, "run_index.csv.gz"), index=False)
        print("index rows:", len(idx))
    elif cmd in ("runs", "baseline"):
        from concurrent.futures import ProcessPoolExecutor, as_completed
        nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
        if cmd == "runs":
            jobs = [(_build_one, n) for n in (argv[2:] or list(SETTINGS))]
        else:
            jobs = [(_build_baseline, d) for d in (argv[2:] or ["mimic", "ham", "civilcomments"])]
        with ProcessPoolExecutor(max_workers=nproc) as ex:
            futs = {ex.submit(f, a): a for f, a in jobs}
            for fu in as_completed(futs):
                try:
                    print(fu.result(), flush=True)
                except Exception as e:  # keep going, report at the end
                    print("FAILED", futs[fu], repr(e), flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv)
