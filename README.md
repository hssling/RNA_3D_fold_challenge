# RNA 3D Fold Challenge

Predict RNA 3D structures from sequence for the Kaggle competition. This repo is a clean, reproducible
workspace to iterate from baseline to stronger models.

## Quick start
1. Put your API token in `~/.kaggle/kaggle.json` (or export `KAGGLE_USERNAME` and `KAGGLE_KEY`).
2. Download data:
   `./scripts/download_data.sh <competition-slug>`
3. Or download only core CSVs:
   `./scripts/download_core_data.sh <competition-slug>`
4. Create a baseline submission:
   `./scripts/build_baseline_submission.py --output submission_baseline.csv`
5. Score locally (requires USalign in `data/usalign/USalign`):
   `./scripts/score_local.py --submission submission_baseline.csv`
6. Preprocess train labels into per-target NPZs:
   `./scripts/preprocess_train.py --max-length 2048`
7. Train an EGNN baseline:
   `./scripts/train_egnn.py --data-dir data/processed/train --max-length 2048`
8. Predict with EGNN (falls back to helix for long targets):
   `./scripts/predict_egnn.py --checkpoint outputs/egnn.pt --output submission_egnn.csv`

## Project layout
- `data/raw`: downloaded competition files
- `data/processed`: cleaned/parsed artifacts
- `scripts/download_data.sh`: Kaggle download helper
- `scripts/download_core_data.sh`: download minimal CSVs for development
- `scripts/build_baseline_submission.py`: generate a simple helix baseline
- `scripts/score_local.py`: local TM-score evaluation (USalign)
- `scripts/preprocess_train.py`: stream train labels into per-target NPZs
- `scripts/train_egnn.py`: EGNN training loop
- `scripts/predict_egnn.py`: EGNN inference + submission writer
- `src/rna3d`: modeling and data code
- `notebooks`: exploration and analysis

## Info I still need from you
- Compute budget (CPU/GPU, memory, time limits)

## Plan (high level)
1. Inspect data schema, target format, and metric; lock a local validation harness.
2. Build ingestion + feature pipeline and a naive baseline submission.
3. Add stronger models (SE(3)-equivariant GNN or pretrained RNA structure models).
4. Iterate with CV, ablations, and ensembling until leaderboard stabilizes.
