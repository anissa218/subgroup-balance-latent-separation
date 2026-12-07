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
- README: CheXpert data access, processing and run commands; run commands for the TV-regularisation experiment and its accuracy-matched control; new analysis notebooks.

### Fixed
- `src/data/` and `configs/data/` were missing from the repository because the `.gitignore` rule `data/` also matched them. The rule now ignores only the top-level `/data/` folder, and the existing data modules and data configs are included unchanged.
- Added the `.project-root` marker file that `src/train.py` needs to locate the repository root.
- README: data-processing scripts are in `scripts/`, not `scripts/data_processing/`.
