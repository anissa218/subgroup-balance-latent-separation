# Changelog

## Revision

### Added
- **CheXpert** (Y = Pleural Effusion) as an additional dataset:
  - data module `src/data/chexpert_datamodule.py` and dataset `src/data/components/CHEXPERT.py` (same image pre-processing and transforms as MIMIC-CXR);
  - configs `configs/data/chexpert.yaml`, `configs/model/chexpert.yaml` and `configs/experiment/chexpert_pleural_effusion_{pretrain,llrt,fft,scratch}.yaml` (pre-training, last-layer fine-tuning, full fine-tuning, training from scratch; hyperparameters reused from MIMIC);
  - `scripts/chexpert_make_splits.py`: label CSVs, patient-disjoint splits, binary attributes and allocation sets;
  - `scripts/chexpert_pack_cache.py`, `scripts/chexpert_check_cache.py`: optional packed-image cache (off by default; identical tensors).
- `src/utils/callbacks.py`: `FreshEarlyStopping`. CheXpert last-layer fine-tuning uses it, so that early stopping does not inherit its state from the resumed pre-training checkpoint.
- `scripts/mimic_make_handicap_splits.py`: subsampled pre-training files for the accuracy-matched (unregularised) control of the TV-regularisation experiment.
- README: CheXpert data access, processing and run commands; run commands for the TV-regularisation experiment and its accuracy-matched control; new analysis notebooks; how to build the analysis inputs.
- Analysis:
  - `final_notebooks/statistics.ipynb` and `src/utils/stats_utils.py`: all correlation tests with Benjamini–Hochberg-adjusted p-values within each family of tests, block-permutation p-values for the alternative-explanation plots, 95% confidence intervals and a meta-analysis. Figure legends show the signed Pearson r and the adjusted p-value.
  - `src/utils/tidy_utils.py`, `src/utils/tidy_distances.py`: per-run results and per-checkpoint distance tables that the notebooks read.
  - CheXpert sections in `pretrained_distances.ipynb` and `finetuned_alloc_sensitivity.ipynb` (last-layer fine-tuning, full fine-tuning, from scratch).
  - `final_notebooks/alternative_explanations.ipynb`: the alternative explanations for every dataset, and a model controlling for them jointly.
  - `final_notebooks/regularisation_analysis.ipynb` and `src/utils/reg_distances.py`: regularisation experiment with the accuracy-matched controls, and the TV of each model.
  - `src/utils/alloc_distances.py`: TV across allocations under full fine-tuning, and the TV vs WD / FD comparison. This figure code was not in the final notebooks before.

### Fixed
- `src/data/` and `configs/data/` were missing from the repository because the `.gitignore` rule `data/` also matched them. The rule now ignores only the top-level `/data/` folder, and the existing data modules and data configs are included unchanged.
- Added the `.project-root` marker file that `src/train.py` needs to locate the repository root.
- README: data-processing scripts are in `scripts/`, not `scripts/data_processing/`.
- `requirements.txt`: added the packages the code imports but did not list (numpy, scipy, scikit-learn, statsmodels, pyarrow, matplotlib, seaborn, transformers, peft).
- Analysis notebooks:
  - Scatter legends printed r² labelled as r.
  - Run selection: one run per pre-training checkpoint × data split. Before, the first run folders in directory order were taken, which could include re-runs; the same applies to the foundation-model and PEFT notebooks.
  - One TV estimator (full feature space) throughout; some figures used TV on principal components.
  - Extreme-allocation slopes use each group's own 0–10 % and 90–100 % allocations (only 0–10 % was used).
  - Full fine-tuning: learning rates in the analysis set-up (MIMIC, CivilComments) corrected, and HAM10000 now uses the pre-trained distances (it used the from-scratch ones).
  - CivilComments last-layer fine-tuning uses the same run family in figures and tables.
- Absolute paths and user names removed from configs and data-processing scripts; notebook outputs cleared.
