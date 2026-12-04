"""Build CheXpert (Y = Pleural Effusion) splits and allocation sets.

Run from the repo root (CPU; ~5 min):
    python scripts/chexpert_make_splits.py --chexpert-dir /path/to/CheXpert-v1.0-small \
        --plus-csv data/CHEXPERT/df_chexpert_plus_240401.csv

Inputs: CheXpert-v1.0-small (train.csv + images; the absolute image paths are written into the CSVs) and the
CheXpert Plus metadata table df_chexpert_plus_240401.csv (race, ethnicity, insurance, interpreter, BMI, deceased,
report order).

Label policy (mirrors MIMIC process_data.ipynb): original CheXpert-labeler train.csv labels,
Y = 1 if Pleural Effusion == 1 else 0 (blank -> 0), uncertain (-1) rows dropped; rows missing from CheXpert Plus or
with unknown sex / missing age dropped. Unknown / refused categories of an attribute -> NaN (excluded from that
attribute's groups only).

Splits: patient-disjoint (seed 42), sized like MIMIC: 12.3% of patients test (~26k images),
15.6% pre-training (~33k images incl. val; 5/6 train, 1/6 val), rest fine-tuning pool (5/6 FT-train, 1/6 FT-val).

Outputs (under data/CHEXPERT/Pleural_Effusion/):
    {train,val}_labels_pretrain.csv, {train,val}_labels.csv (FT pools), test_labels.csv
    K9000/<ATTR>/train_<PCT>_<SEED>.csv.gz (9000 rows) and val_<PCT>_<SEED>.csv.gz (1500 rows); columns ALLOC_COLS
    summary.json, summary_attributes.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from src.utils.data_utils import make_proportion_dfs  # noqa: E402

SMALL = os.path.join(REPO, "data", "CheXpert-v1.0-small")  # --chexpert-dir
PLUS = os.path.join(REPO, "data", "CHEXPERT", "df_chexpert_plus_240401.csv")  # --plus-csv
OUT_DIR = os.path.join(REPO, "data", "CHEXPERT", "Pleural_Effusion")  # --out-dir

ALLOC_ATTRS = [
    "ViewPosition_binary", "Procedure_binary", "Support_Devices_binary",
    "Gender_binary", "Age_binary", "Race_binary", "Ethnicity_binary", "Insurance_binary",
    "Interpreter_binary", "BMI_binary", "Deceased_binary", "FollowUp_binary", "Random_binary",
]
EXTRA_ATTRS = ["APPA_binary", "MultiView_binary"]  # near-duplicates of Procedure; summary only
SEEDS = [42, 43, 44]
K = 9000
K_VAL = 1500
MIN_TEST_CELL = 200
TEST_FRAC = 0.123  # of patients
PRE_FRAC = 0.156   # of patients
ALLOC_COLS = ["p", "path", "pid", "Y"]  # + all *_binary attributes
PLUS_COLS = ["path_to_image", "deid_patient_id", "patient_report_date_order", "age", "sex", "race", "ethnicity",
             "interpreter_needed", "insurance_type", "recent_bmi", "deceased"]


def binary(cond, valid=None):
    out = np.where(cond, 1.0, 0.0)
    if valid is not None:
        out[~np.asarray(valid)] = np.nan
    return out


def build_table():
    d = pd.read_csv(os.path.join(SMALL, "train.csv"))
    assert len(d) == 223_414
    d["p"] = d["Path"].str.replace("CheXpert-v1.0-small/", "", regex=False)
    d["path"] = SMALL + "/" + d["p"]
    plus = pd.read_csv(PLUS, usecols=PLUS_COLS)
    d = d.merge(plus, left_on="p", right_on="path_to_image", how="left", validate="1:1")
    d["pid"] = d["p"].str.split("/").str[1]
    d["study"] = d["p"].str.rsplit("/", n=1).str[0]
    n = {"raw": len(d)}

    d = d[d["Pleural Effusion"] != -1].copy()
    n["drop_uncertain"] = len(d)
    d["Y"] = (d["Pleural Effusion"] == 1).astype(int)
    d = d[d["path_to_image"].notna() & d["sex"].isin(["Male", "Female"]) & d["age"].notna()].copy()
    n["drop_missing_demo"] = len(d)

    # study-level view composition (computed after filtering, on the images we keep)
    st = d.groupby("study")["AP/PA"].agg(lambda s: "PA" if (s == "PA").any() else ("AP" if (s == "AP").any() else "none"))
    d["study_view"] = d["study"].map(st)
    nviews = d.groupby("study")["p"].transform("count")

    d["ViewPosition_binary"] = binary(d["Frontal/Lateral"] == "Frontal")  # 0 Lateral / 1 Frontal (MIMIC)
    d["Procedure_binary"] = binary(d["study_view"] == "PA", valid=d["study_view"].isin(["AP", "PA"]))  # 0 AP study / 1 PA study
    d["APPA_binary"] = binary(d["AP/PA"] == "PA", valid=d["AP/PA"].isin(["AP", "PA"]))
    d["MultiView_binary"] = binary(nviews > 1)
    d["Support_Devices_binary"] = binary(d["Support Devices"] == 1.0)  # MIMIC definition
    d["Gender_binary"] = binary(d["sex"] == "Male")
    d["Age_binary"] = binary(d["Age"] > 60)  # MIMIC code: <=60 / >60 (train.csv age)
    d["Race_binary"] = binary(d["race"] == "White", valid=~d["race"].isin(["Unknown", "Patient Refused"]))
    d["Ethnicity_binary"] = binary(d["ethnicity"] == "Hispanic/Latino",
                                   valid=d["ethnicity"].isin(["Hispanic/Latino", "Non-Hispanic/Non-Latino"]))
    d["Insurance_binary"] = binary(d["insurance_type"] == "Private Insurance", valid=d["insurance_type"] != "Unknown")
    d["Interpreter_binary"] = binary(d["interpreter_needed"] == "Yes", valid=d["interpreter_needed"].isin(["Yes", "No"]))
    d["BMI_binary"] = binary(d["recent_bmi"] >= 30, valid=d["recent_bmi"].notna() & (d["recent_bmi"] >= 10))
    d["Deceased_binary"] = binary(d["deceased"] == "Yes", valid=d["deceased"].isin(["Yes", "No"]))
    d["FollowUp_binary"] = binary(d["patient_report_date_order"] > 1)
    d["Random_binary"] = np.random.default_rng(42).integers(0, 2, size=len(d)).astype(float)

    keep = ["p", "path", "pid", "study", "Y", "Pleural Effusion", "Sex", "Age", "Frontal/Lateral", "AP/PA",
            "Support Devices", "race", "ethnicity", "insurance_type", "interpreter_needed",
            "recent_bmi", "deceased", "patient_report_date_order"] + ALLOC_ATTRS + EXTRA_ATTRS
    return d[keep].reset_index(drop=True), n


def main():
    global SMALL, PLUS, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--chexpert-dir", default=SMALL, help="CheXpert-v1.0-small directory (contains train.csv)")
    ap.add_argument("--plus-csv", default=PLUS, help="CheXpert Plus metadata df_chexpert_plus_240401.csv")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    SMALL, PLUS, OUT_DIR = os.path.abspath(args.chexpert_dir), args.plus_csv, args.out_dir

    d, n = build_table()
    pids = np.unique(d["pid"])
    rest, te = train_test_split(pids, test_size=TEST_FRAC, random_state=42)
    ft, pre = train_test_split(rest, test_size=PRE_FRAC / (1 - TEST_FRAC), random_state=42)
    pre_tr, pre_va = train_test_split(pre, test_size=1 / 6, random_state=42)
    ft_tr, ft_va = train_test_split(ft, test_size=1 / 6, random_state=42)
    parts = {"train_labels_pretrain": pre_tr, "val_labels_pretrain": pre_va,
             "train_labels": ft_tr, "val_labels": ft_va, "test_labels": te}
    splits = {k: d[d["pid"].isin(set(v))].reset_index(drop=True) for k, v in parts.items()}
    pid_sets = [set(s["pid"]) for s in splits.values()]
    assert sum(len(s) for s in pid_sets) == len(set.union(*pid_sets)) == len(pids)  # patient-disjoint, complete
    assert sum(len(s) for s in splits.values()) == len(d)
    ft_train, ft_val, test = splits["train_labels"], splits["val_labels"], splits["test_labels"]

    min_cells = {}
    for a in ALLOC_ATTRS:
        n_tr, n_va = ft_train[a].value_counts(), ft_val[a].value_counts()
        assert min(n_tr.get(0, 0), n_tr.get(1, 0)) >= K, (a, n_tr.to_dict())
        assert min(n_va.get(0, 0), n_va.get(1, 0)) >= K_VAL, (a, n_va.to_dict())
        cells = test.groupby([a, "Y"]).size().reindex(pd.MultiIndex.from_product([[0.0, 1.0], [0, 1]]), fill_value=0)
        min_cells[a] = int(cells.min())
        assert min_cells[a] >= MIN_TEST_CELL, (a, cells.to_dict())

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, s in splits.items():
        s.to_csv(os.path.join(OUT_DIR, f"{name}.csv"), index=False)

    n_files = 0
    for seed in SEEDS:
        for a in ALLOC_ATTRS:
            out = os.path.join(OUT_DIR, f"K{K}", a)
            os.makedirs(out, exist_ok=True)
            for pool, k, tag in [(ft_train, K, "train"), (ft_val, K_VAL, "val")]:
                for pct, s in make_proportion_dfs(pool, a, k, seed):
                    assert len(s) == k and s[a].sum() == int(pct / 100 * k) and s[a].notna().all()
                    s[ALLOC_COLS + ALLOC_ATTRS + EXTRA_ATTRS].to_csv(os.path.join(out, f"{tag}_{pct}_{seed}.csv.gz"), index=False)
                    n_files += 1
    assert n_files == len(ALLOC_ATTRS) * 11 * len(SEEDS) * 2

    rows = []
    for a in ALLOC_ATTRS + EXTRA_ATTRS:
        row = {"attribute": a, "alloc_attr": a in ALLOC_ATTRS}
        for name, s in [("all", d), ("ft_train", ft_train), ("ft_val", ft_val), ("test", test), ("pre_train", splits["train_labels_pretrain"])]:
            row[f"{name}_n_defined"] = int(s[a].notna().sum())
            row[f"{name}_p_a1"] = s[a].mean()
            row[f"{name}_n_a0"] = int((s[a] == 0).sum())
            row[f"{name}_n_a1"] = int((s[a] == 1).sum())
        for name, s in [("all", d), ("ft_train", ft_train), ("test", test)]:
            for v in (0, 1):
                row[f"{name}_p_y1_given_a{v}"] = s.loc[s[a] == v, "Y"].mean()
        cells = test.groupby([a, "Y"]).size().reindex(pd.MultiIndex.from_product([[0.0, 1.0], [0, 1]]), fill_value=0)
        row["test_min_cell"] = int(cells.min())
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT_DIR, "summary_attributes.csv"), index=False)
    sizes = {k: len(v) for k, v in splits.items()}
    summary = {"row_filtering": n, "n_patients": int(len(pids)), "sizes": sizes,
               "n_patients_per_split": {k: int(v["pid"].nunique()) for k, v in splits.items()},
               "K": K, "K_val": K_VAL, "seeds": SEEDS, "alloc_attrs": ALLOC_ATTRS, "n_alloc_files": n_files,
               "p_y1": {k: float(v["Y"].mean()) for k, v in splits.items()}, "test_min_cell": min_cells,
               "phi_all": d[ALLOC_ATTRS + EXTRA_ATTRS].corr().round(3).to_dict()}
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ["row_filtering", "sizes", "n_patients_per_split", "p_y1", "n_alloc_files", "test_min_cell"]}, indent=1))
    print(summ[["attribute", "all_n_defined", "all_p_a1", "all_p_y1_given_a0", "all_p_y1_given_a1",
                "ft_train_n_a0", "ft_train_n_a1", "test_n_a0", "test_n_a1", "test_min_cell"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
