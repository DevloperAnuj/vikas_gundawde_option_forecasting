# Objective 4 (d) · Phase 3 — Metrics & reporting

> **Objective:** *"To compare the results with existing models by computing volatilities."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 8 |
| **Status** | Partial |

## Done

- Export of `training_history.png` (loss/MAE curves) and side-by-side test tables.
- Trained model artifacts downloadable from the notebook.

## Remaining

- Save test metrics as `model/test_metrics.json` and load them into the dashboard
  sidebar (currently placeholder `"from Colab"` text).
- Per-segment breakdown: CE vs PE, ITM vs ATM vs OTM, time-to-expiry buckets.
- Error-distribution / model-performance tab.

## Files

- `app.py` (sidebar metrics expander — placeholder)
- `option_trading_colab_training.ipynb` (metrics computation)

## Verification (planned)

Dashboard shows real MSE/MAE/MAPE/R² values sourced from `test_metrics.json`.
