# Evaluation Snapshot (tracked)

**Updated:** 2026-11-16

## Default runtime model — `models/grading_fusion.pth`

Locked APTOS stratified hold-out (15%, seed 42, **n=550**):

| Metric | Value |
|--------|-------|
| Accuracy | **79.27%** |
| Cohen's κ (quadratic) | **0.8503** |
| Referable DR sensitivity (grade ≥ 2) | **0.8789** |
| Referable DR specificity | **0.9419** |

Chosen as **default** because screening prioritizes referable sensitivity.

## Experimental weighted model — `models/grading_fusion_weighted.pth`

Class-weighted + ordinal-penalty training (partial epoch budget; resume supported):

| Metric (same locked hold-out) | Value |
|-------------------------------|-------|
| Accuracy | **80.36%** |
| Cohen's κ (quadratic) | **0.8659** |
| Referable sensitivity | **0.8475** |
| Referable specificity | **0.9602** |

Better κ/accuracy, **lower** referable sensitivity. Kept as opt-in via `configs/config.yaml` `grading.checkpoint`.

Baseline backup: `models/backups/grading_fusion_baseline_pre_weighted.pth`

## Other checks

| Check | Result |
|-------|--------|
| APTOS processed test | Acc 77.8%, κ 0.850 (`outputs/aptos_processed_test_metrics.json`) |
| ONNX vs PyTorch argmax | 96.9% on 32 images (`outputs/onnx_parity.json`) |
| Messidor | Blocked until verified official labels |

**Not** FDA-comparable. **Not** multi-site external validation.
