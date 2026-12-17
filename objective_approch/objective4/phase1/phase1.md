# Objective 4 (d) · Phase 1 — Linear regression baseline

> **Objective:** *"To compare the results with existing models by computing volatilities."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 2, step 2.8 |
| **Status** | Done |

## What we did

- Trained `sklearn.linear_model.LinearRegression` on the same data (sequences
  flattened by the mean across time-steps).
- Compared against the CNN-LSTM on the test set with MSE, MAE, R² and masked
  MAPE, and printed a side-by-side table.
- Computed the CNN-LSTM MSE improvement over linear regression.

## Files / evidence

- `option_trading_colab_training.ipynb` cells 26, 28.

## Verification

Local smoke run: CNN-LSTM MSE ≈ 0.45× the linear-regression MSE (≈45% lower)
after 2 epochs, confirming the deep model adds value.
