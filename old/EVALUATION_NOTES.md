# Locked evaluation notes (RetinaScan AI)

## Scope
- **Internal APTOS hold-out only** — not independent external clinical validation.
- **Not FDA-comparable** and not suitable for regulatory or marketing performance claims.

## Methodology
- Labels: `data/raw/aptos/train.csv` (APTOS 2019 (Kaggle train labels)).
- Hold-out: stratified split `test_size=0.15`, `random_state=42`; manifest `outputs\locked_holdout.csv`.
- Model: `models/grading_fusion.pth` (grading_fusion_v1), temperature scaling: True.
- Inference path: `grade_image` via `ModelRegistry` on device `cuda`.
- Clinical features: `data\processed\aptos\clinical_features.csv`.
- Metrics: accuracy, quadratic weighted Cohen's kappa, 5-class confusion matrix, sklearn classification report, referable DR (grade ≥ 2) sensitivity/specificity.

## This run
- UTC timestamp: 2026-11-16T10:20:56Z
- Evaluated samples: 550 (hold-out pool size 550).

## Headline metrics (from this run)
- Accuracy: 79.27%
- Quadratic weighted κ: 0.8503
- Referable DR sensitivity: 0.8789 (specificity: 0.9419)

Regenerate: `.venv/Scripts/python.exe scripts/tools/run_locked_evaluation.py`
