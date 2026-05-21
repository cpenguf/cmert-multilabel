# Context-Enhanced Memory-Refined Transformer (CMeRT)

This repository is based on the CVPR 2025 paper
[`Context-Enhanced Memory-Refined Transformer for Online Action Detection`](https://github.com/pangzhan27/cmert.io),
with additional engineering updates in this branch for blood procedure datasets.

## Branch Scope

This branch (`cmert-multilabel-repo`) adds:
- Multi-label training/evaluation support (BCE-based pipeline)
- BloodDraw, BloodAnalysis, and Splint dataset configs
- Data conversion notebooks for Label Studio style annotations
- Feature extraction scripts (DINOv3 + VideoMAEv2, RVM, SigLIP2)
- Dataset balancing utilities
- Training/evaluation shell scripts for single-label and multi-label runs

Original benchmark configs are still present:
- `configs/THUMOS/*`
- `configs/CrossTask/*`

## Repository Layout

- `configs/BloodDraw/`, `configs/BloodAnalysis/`, and `configs/Splint/`: model configs
- `scripts/`: extraction, training, and evaluation scripts
- `notebooks/`: annotation-to-target conversion notebooks
- `src/rekognition_online_action_detection/`: core model and pipeline code

## Data Preparation (Blood Datasets)

1. Convert annotations into per-frame targets using notebooks:
   - `notebooks/convert_blooddraw_labelstudio_to_cmert_target_perframe.ipynb`
   - `notebooks/convert_bloodanalysis_labelstudio_to_cmert_target_perframe.ipynb`
2. Build or update data-info entries (if using balanced sampling):
   - `scripts/build_blooddraw_balanced_data_info.py`
   - `scripts/build_bloodanalysis_balanced_data_info.py`
3. Extract features for training/eval:
   - BloodDraw: `scripts/extract_blooddraw_dinov3_videomaev2_features.sh`
   - BloodAnalysis: `scripts/extract_bloodanalysis_dinov3_videomaev2_features.sh`


## Splint Support

Splint support is single-label by default and expects prepared CMeRT data files under `data/Splint/`, matching the BloodDraw/BloodAnalysis pattern used in this repo. Data conversion scripts are not included in this repository; prepare the per-frame targets and `session_index.csv` externally, then place them under the expected data folder.

Expected local files after data preparation:

```text
data/Splint/session_index.csv
data/Splint/target_perframe_singlelabel/*.npy
data/Splint/features/...
```

Feature extraction, training, and evaluation launchers are available as:
- `scripts/extract_splint_dinov3_videomaev2_features.sh`
- `scripts/train_splint_cmert_singlelabel_local.sh`
- `scripts/eval_splint_cmert_singlelabel_repo_aligned_local.sh`
- `scripts/select_splint_best_checkpoint_by_complete_accuracy_start_local.sh`

## Training

Examples:

```bash
# BloodDraw multi-label
bash scripts/train_blooddraw_cmert_multilabel.sh

# BloodAnalysis single-label (balanced)
bash scripts/train_bloodanalysis_cmert_singlelabel_balanced.sh
```

Alternative presets and balanced variants are also available in `scripts/`.

## Evaluation

Examples:

```bash
# BloodDraw multi-label repo-aligned evaluation
bash scripts/eval_blooddraw_cmert_multilabel_repo_aligned.sh

# BloodAnalysis single-label repo-aligned evaluation
bash scripts/eval_bloodanalysis_cmert_singlelabel_repo_aligned.sh
```

## Notes

- This repo intentionally ignores large artifacts via `.gitignore`
  (`checkpoints/`, `outputs/`, `logs/`, `models/`, large dataset artifacts).
- Update dataset paths and checkpoint paths in scripts/configs before running.

## Acknowledgements

This codebase is built upon [`TeSTra`](https://github.com/zhaoyue-zephyrus/TeSTra)
and [`MAT`](https://github.com/Echo0125/MAT-Memory-and-Anticipation-Transformer).
