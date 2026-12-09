# NeuroFlow-Lite results (generated on Runpod)

Held-out pairs: 128 (test subjects x Δt ∈ {12,24,36,48} months)

| ROI | Identity MAE (mm³) | Bridge MAE (mm³) | Win rate | Change-corr | True Δ% | Pred Δ% |
|---|---|---|---|---|---|---|
| hippocampus | 32 | 12 | 0.85 | 0.91 | -0.6 | -0.3 |
| ventricles | 1956 | 642 | 0.82 | 0.91 | +2.3 | +2.2 |
| whole_brain | 16103 | 3063 | 0.86 | 0.97 | -1.4 | -1.4 |
| whole-volume SSIM | 0.9782 | 0.9928 | | | | |

## Δt response

| ROI | Direction acc. | Monotonicity ρ | 2×Δt scaling (pred / true) |
|---|---|---|---|
| hippocampus | 95% | 0.98 | 3.44× / 3.22× |
| ventricles | 100% | 1.00 | 1.85× / 2.35× |
| whole_brain | 100% | 1.00 | 1.92× / 2.11× |

## CDR counterfactual (same baseline, Δt = 36 months)

| CDR | hippocampus | ventricles | whole_brain |
|---|---|---|---|
| 0.0 | -0.1% | +1.4% | -1.1% |
| 0.5 | -6.5% | +7.2% | -3.9% |
| 1.0 | -16.2% | +12.5% | -6.6% |
| 2.0 | -5.1% | +6.7% | -3.7% |
