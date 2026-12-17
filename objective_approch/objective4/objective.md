# Objective 4 (d) — **Compare** with existing models

**Synopsis wording (§6):**

> *"To compare the results with existing models by computing volatilities."*

| | |
|---|---|
| **Objective** | (d) — 4 of 4 |
| **Domain** | Benchmarking · model evaluation |
| **Status** | Done — CNN-LSTM vs LR (6 regimes), B-S reference, and the volatility comparison |

## What it means

Benchmark the CNN-LSTM against established pricing approaches:

1. **Linear regression** — a classical statistical baseline.
2. **Black-Scholes** — the parametric industry standard.

The phrasing *"by computing volatilities"* additionally calls for a volatility
model comparison (GARCH / IV) — now provided by objective 2 (GARCH baseline +
deep IV-change model) and surfaced in the dashboard.

## Success criteria

- Side-by-side test metrics: CNN-LSTM vs Linear Regression (MSE, MAE, R², MAPE).
- Black-Scholes reference vs model prediction with deviation (%).
- Metrics surfaced in the dashboard (not placeholders).

## Key artifacts

- Baseline & comparison: `option_trading_colab_training.ipynb` cells 26, 28
- B-S comparison & payoff: `app.py`
- Curves: `training_history.png`
- Volatility comparison: `model/garch_metrics.json`, `model/iv_perstrike_metrics.json`
