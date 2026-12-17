# Objective 2 (b) · Phase 2 — LSTM IV-change model

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6B |
| **Status** | Done — model built and evaluated; **no edge over the naive baseline** (honest result) |

## What we did

- Built a daily feature matrix (10 features): log return, daily range, `|return|`,
  5d/21d realised vol, current IV, **IV mean-reversion** `iv_dev` and `dIV_past`,
  open-interest change, put-call ratio. (The mean-reversion features matter — daily
  IV change has negative lag-1 autocorrelation.)
- 20-day input sequences; **chronological** 70/15/15 split; scaler fit on train only.
- Architecture (per `docs/objective_b_implementation.md`):
  `LSTM(64) → LSTM(32) → Dense(16, ReLU) → Dense(1)`, Adam, early stopping.
- Exported `model/iv_forecast_model.keras` + `model/iv_scaler.pkl`.
- Compared on the **same** held-out window against Random-Walk, **AR(1)** and GARCH.

## Results (held-out window, 72 days)

| Model | MAE (pp) | RMSE (pp) | Direction hit |
|---|---|---|---|
| Random walk (`Δ = 0`) | **0.656** | **0.896** | — |
| AR(1) mean reversion | 0.659 | 0.890 | 0.43 |
| **LSTM** | 0.663 | 0.902 | 0.49 |
| GARCH raw | 2.225 | 2.807 | 0.58 |
| GARCH calibrated | 2.245 | 2.844 | 0.60 |

## Findings — an honest (null) result

- **No model beats the random walk on magnitude** for the *daily* IV change.
- Daily ATM IV change is **essentially unpredictable**: after cleaning, its change
  std is 1.1pp and its lag-1 autocorrelation is weak (~ −0.12).
- The **LSTM matches the random walk** (0.663 vs 0.656) — with ~311 training
  sequences it learns to predict ≈ the mean and adds no skill.
- GARCH is a poor magnitude forecaster here but keeps a **modest directional edge
  (~60%)**.
- **Root cause:** the daily aggregate series is tiny (~470 sequences) for a deep
  sequence model, and its only predictable component is simple mean reversion that
  an AR(1) already captures.

## Horizon note (why daily is the wrong framing)

The **forward 5-day** IV change *is* predictable — trailing 5-day change →
forward 5-day change has autocorrelation **−0.31**, and an AR(1) beats the random
walk by **11%** with a **69% direction hit**. But a plain AR(1) captures it, and the
LSTM does not add value on ~300 sequences. The predictable signal is mean reversion;
the deep model needs the **data-rich per-strike target** to be justified.

## Files / evidence

| Artifact | Location |
|---|---|
| Notebook (phase 2 cells) | `volatility_forecast_colab.ipynb` |
| Model + scaler | `model/iv_forecast_model.keras`, `model/iv_scaler.pkl` |
| Metrics | `model/iv_forecast_metrics.json` |
| Training + test plot | `model/iv_training_history.png` |
| Local pre-Colab harness | [`../tests/test_colab_volatility.py`](../tests/test_colab_volatility.py) |

## Verification

`.venv/Scripts/python test_colab_volatility.py` → **PASSED** (feature build, sequence
split, LSTM train, baseline comparison and artifact export all run locally).

## Next step

✅ Done as [phase2b](../phase2b/phase2b.md): the per-strike deep model reaches
**R² ≈ 0.21** and beats the random walk by **11% RMSE** — the positive result this
objective needed.
