"""Accuracy-matched control for the TV-regularisation experiment.

Writes stratified (Y x A) subsamples of the pre-training files used by the
unregularised / regularised models, so that an unregularised model can be trained
to the same overall accuracy as the TV-regularised one.

Pre-training files (the same files the regularised / unregularised models are pre-trained on; see README):
  ViewPosition_binary                      train_60_42.csv
  PerformedProcedureStepDescription_binary train_50_42.csv
Validation files are left unchanged (full val_*_42.csv).

Output: data/MIMIC/Pleural_Effusion/<ATTR>/1.0/handicap/train_<P>_42_f<F>.csv
Run from the repo root: python scripts/mimic_make_handicap_splits.py
"""
import os

import pandas as pd

ROOT = "data/MIMIC/Pleural_Effusion"
PRETRAIN = {
    "ViewPosition_binary": "60",
    "PerformedProcedureStepDescription_binary": "50",
}
FRACTIONS = [0.02, 0.05, 0.10, 0.25]
SEED = 42


def ftag(f: float) -> str:
    return f"{int(round(f * 100)):03d}"  # 0.02 -> "002"


def main() -> None:
    for attr, prop in PRETRAIN.items():
        src = f"{ROOT}/{attr}/1.0/train_{prop}_42.csv"
        df = pd.read_csv(src)
        out_dir = f"{ROOT}/{attr}/1.0/handicap"
        os.makedirs(out_dir, exist_ok=True)
        for f in FRACTIONS:
            sub = df.groupby(["Y", attr], group_keys=False).sample(frac=f, random_state=SEED)
            sub = sub.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
            out = f"{out_dir}/train_{prop}_42_f{ftag(f)}.csv"
            sub.to_csv(out, index=False)
            comp = sub.groupby(["Y", attr]).size().to_dict()
            print(f"{out}: n={len(sub)} (of {len(df)}), P(A=1)={sub[attr].mean():.3f}, "
                  f"P(Y=1)={sub['Y'].mean():.3f}, cells={comp}")


if __name__ == "__main__":
    main()
