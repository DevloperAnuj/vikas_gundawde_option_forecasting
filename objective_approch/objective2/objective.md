# Objective 2 (b) — Calculate **change in implied volatility**

**Synopsis wording (§6):**

> *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Objective** | (b) — 2 of 4 |
| **Domain** | Deep learning · volatility forecasting |
| **Status** | Done — GARCH baseline, daily LSTM (null), per-strike MLP (R²≈0.21) and dashboard Mode B; premium MAPE −5.7pp |

## What it means

Implied volatility must be a **predicted output**, not only an input feature.
The model must estimate how IV changes from one period to the next:

```
target = IV_(t+1) − IV_t   (change in implied volatility)
```

The predicted IV change is then added to the current IV and fed into the
premium / time-value CNN-LSTM.

**Which IV point?** IV is a *surface* (strike × expiry × time), so the target is
only defined once a point is fixed. The **primary** target is the daily
**constant-maturity (~30d) ATM** IV change — comparable across days, free of
contract-rollover noise, and aligned with the single-variance GARCH baseline. The
**secondary** target is the per-strike `diff(IV)` (the literal synopsis wording,
and far more data-rich). Full rationale in [phase0](phase0/phase0.md#why-constant-maturity-atm-is-primary-and-per-strike-is-secondary).

## Success criteria

- A dedicated volatility model (GARCH baseline + LSTM) predicts IV change.
- Predicted IV change feeds the premium model end-to-end.
- Reported improvement (or not) of premium MAPE with IV forecasting.

## Current state

IV is presently only a dashboard input slider plus a regime label. Design notes
live in [`docs/objective_b_implementation.md`](../../docs/objective_b_implementation.md);
the data reality and decisions are fixed in [phase0](phase0/phase0.md).

**Key data finding:** the real bhavcopy has **no IV column**, so IV must be
**derived by inversion** (as in objective 1). A daily constant-maturity ATM IV
series (494 days) and ~590k per-contract consecutive transitions are available to
build the change target from.

## Runnable checks

```bash
# notebook end-to-end (GARCH baseline, daily LSTM, per-strike MLP, artifact export)
.venv/Scripts/python objective_approch/objective2/tests/test_colab_volatility.py

# IV-forecast → premium integration (phase 3)
.venv/Scripts/python objective_approch/objective2/tests/test_iv_forecast.py
```
