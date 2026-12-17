# Objective 2 (b) · Phase 1 — GARCH volatility baseline

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6A |
| **Status** | Planned |

## Why this phase

Objective (b) needs IV **as an output** (a predicted *change*), not just as an
input feature. This phase builds the classical statistical baseline to compare
the deep-learning model against.

## Planned work

1. New Colab notebook `volatility_forecast_colab.ipynb`; fetch 3+ years of
   Nifty50 daily returns (`yfinance "^NSEI"`).
2. Fit `GARCH(1,1)` with `arch.arch_model(returns, vol='Garch', p=1, q=1)`.
3. Generate 1-step-ahead volatility forecasts and compare with realized vol.
4. Report RMSE / MAE for the GARCH baseline.

## Current state

Not started. IV is presently only a dashboard input slider.

## Files (planned)

- `volatility_forecast_colab.ipynb`
- `src/iv_forecast.py` (later phases)
