# Context-Enhanced Memory-Refined Transformer (CMeRT)

This repository is based on the CVPR 2025 paper
[`Context-Enhanced Memory-Refined Transformer for Online Action Detection`](https://github.com/pangzhan27/cmert.io),
with additional engineering updates in this branch for blood procedure datasets.

## Branch Scope

This branch (`cmert-multilabel-repo`) adds:
- Multi-label training/evaluation support (BCE-based pipeline)
- BloodDraw and BloodAnalysis dataset configs
- Data conversion notebooks for Label Studio style annotations
- Feature extraction scripts (DINOv3 + VideoMAEv2, RVM, SigLIP2)
- Dataset balancing utilities
- Training/evaluation shell scripts for single-label and multi-label runs

Original benchmark configs are still present:
- `configs/THUMOS/*`
- `configs/CrossTask/*`

## Repository Layout

- `configs/BloodDraw/` and `configs/BloodAnalysis/`: model configs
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
