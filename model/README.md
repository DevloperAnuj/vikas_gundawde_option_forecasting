# `model/` — Trained model artifacts

Produced by [`../option_trading_colab_training.ipynb`](../option_trading_colab_training.ipynb)
on Google Colab (T4 GPU), trained on the **real 2-year NSE F&O bhavcopy dataset**
(`../data/nifty_options_real.parquet`, 817,667 rows, 2024-12 → 2026-12).

## Objective coverage
- **Objective 1 (a):** the networks approximate **time value** (`premium − intrinsic`).
- **Synopsis §7 / gap #2:** **six separate models** — one per regime
  **CE / PE × ITM / ATM / OTM** (each option type trained separately for each
  moneyness band). The dashboard routes to the right model automatically.
- Moneyness rule (§7): `ATM` if `|S − K| ≤ 1% × S`, else `ITM` if intrinsic > 0,
  else `OTM`. The 1% band is stored in `model_meta.json` (`atm_band`) so training
  and inference cannot drift.

## Files in this folder

| File | What it is | Loaded by |
|------|------------|-----------|
| `option_model_CE_ITM.keras` | CNN-LSTM for Call, In-The-Money | `src/predictor.py::_load_model("CE_ITM")` |
| `option_model_CE_ATM.keras` | CNN-LSTM for Call, At-The-Money | `_load_model("CE_ATM")` |
| `option_model_CE_OTM.keras` | CNN-LSTM for Call, Out-of-The-Money | `_load_model("CE_OTM")` |
| `option_model_PE_ITM.keras` | CNN-LSTM for Put, In-The-Money | `_load_model("PE_ITM")` |
| `option_model_PE_ATM.keras` | CNN-LSTM for Put, At-The-Money | `_load_model("PE_ATM")` |
| `option_model_PE_OTM.keras` | CNN-LSTM for Put, Out-of-The-Money | `_load_model("PE_OTM")` |
| `scalers.pkl` | **Per-regime** `StandardScaler` dict (`{'CE_ATM': scaler, ...}`) | `src/utils.py::normalize_input(regime)` |
| `feature_columns.pkl` | Ordered list of the 8 feature names (same for all regimes) | `src/utils.py` |
| `model_meta.json` | `{target, features, seq_len, atm_band, regimes, models}` — declares the target and the regime→file map | `src/predictor.py::_meta()` |
| `test_metrics.json` | Per-regime test metrics: CNN-LSTM vs Linear Regression (MSE/MAE/R²/MAPE) | dashboard / objective (d) |
| `garch_metrics.json` | Objective 2 (b) phase-1 **GARCH(1,1)** baseline on the ATM IV series | `src/iv_forecast.py` / objective (b) |
| `volatility_history.png` | ATM IV vs GARCH annualised vol vs 21d realised vol (objective 2, phase 1) | report / objective (b) |
| `iv_forecast_model.keras` | Objective 2 (b) phase-2 **LSTM IV-change** forecaster | `src/iv_forecast.py` (phase 3) |
| `iv_scaler.pkl` | Feature scaler for the IV-change model | `src/iv_forecast.py` (phase 3) |
| `iv_forecast_metrics.json` | Phase-2 held-out metrics: LSTM vs RW / AR(1) / GARCH | objective (b) |
| `iv_training_history.png` | LSTM IV-change training curves + held-out test fit | report / objective (b) |
| `iv_perstrike_model.keras` | Objective 2 (b) phase-2b **per-strike** IV-change MLP | objective (b) |
| `iv_perstrike_scaler.pkl` | Feature scaler for the per-strike model | objective (b) |
| `iv_perstrike_metrics.json` | Phase-2b time-based metrics: MLP vs RW / ridge | objective (b) |
| `iv_perstrike_plot.png` | Per-strike MLP training + predicted-vs-actual fit | report / objective (b) |
| `iv_premium_verification.json` | Phase-3 end-to-end premium MAPE with vs without the IV forecast | objective (b) |
| `training_history.png` | 2×3 grid of per-regime training curves — see below | report / top-level README |
| `.gitkeep` | Keeps the otherwise-empty folder tracked by git. | — |

> **Removed:** the earlier single unified `option_model.keras` + `scaler.pkl` were
> deleted once the six regime models were verified.

## Feature order (must match `feature_columns.pkl`)

```
delta · gamma · theta · vega · time_to_expiry_years ·
impliedVolatility · openInterest · underlying_close
```

The four **Greeks are the first four inputs** — Objective 1 (a). The vector is
**identical for all six regimes**; specialisation comes from the separate model +
separate scaler, not from extra features.

## How `model_meta.json` drives the app

```json
{
  "target": "time_value",
  "features": ["delta", "gamma", "theta", "vega", "time_to_expiry_years",
               "impliedVolatility", "openInterest", "underlying_close"],
  "seq_len": 10,
  "atm_band": 0.01,
  "regimes": ["CE_ITM", "CE_ATM", "..."],
  "models": { "CE_ITM": "option_model_CE_ITM.keras", "...": "..." }
}
```

- `target = "time_value"` → app shows `premium = time_value + intrinsic`.
- App computes the regime from `(option type, S, K)` using `atm_band`, then picks
  `models[regime]` and the matching scaler.
- Missing meta / unknown regime → a clear error is raised (there is no single-model fallback).

## Compatibility

Serialized with **Keras 3.15.1 / TensorFlow 2.21**. The local environment needs
`keras>=3.15.1` to deserialize (older Keras fails with
`GlorotUniform.__init__() got an unexpected keyword argument 'input_axes'`).
Enforced in [`../requirements.txt`](../requirements.txt).

## What `training_history.png` represents

A **2×3 grid** of Matplotlib subplots (one per regime), `figsize=(16, 7)`, `dpi=150`.
The x-axis of each panel is the training **epoch**; each shows the MSE loss
(blue = train, red = validation) for that regime's model.

```
        CNN-LSTM Training History - per regime
 ┌───────────┬───────────┬───────────┐
 │  CE_ITM   │  CE_ATM   │  CE_OTM   │   y = MSE loss
 ├───────────┼───────────┼───────────┤
 │  PE_ITM   │  PE_ATM   │  PE_OTM   │   blue = Train, red = Val
 └───────────┴───────────┴───────────┘
```

**How to read it:**

- Each panel is that regime's own training curve — the six panels are independent
  models, so they can converge at different epochs.
- Where the validation curve (red) tracks the train curve (blue), that regime
  generalised well. A rising red curve means overfitting; `EarlyStopping(patience=15,
  restore_best_weights=True)` then keeps the best-validation weights.
- ITM regimes (blue-heavy, low MSE) and OTM regimes are data-rich and train
  smoothly; ATM regimes are thinner and noisier (ATM time value is the most
  non-linear), so expect a wider gap there.

## Reproduce

1. Upload `data/nifty_options_real.parquet` next to the notebook on Colab
   (Files sidebar → upload). Without it the notebook falls back to synthetic data.
2. Run `option_trading_colab_training.ipynb` on Colab with a T4 GPU.
3. The final cell downloads the six `*.keras` files plus `scalers.pkl`,
   `feature_columns.pkl`, `model_meta.json`, `test_metrics.json`,
   `training_history.png`.
4. Drop those files here (this folder).
