# Objective 2 (b) · Phase 2 — LSTM IV-change model

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6B |
| **Status** | Planned |

## Planned work

- Sequence dataset: window of 20 days of log returns, volume change, open
  interest change, put-call ratio, previous IV.
- **Target:** `IV_t+1 − IV_t` (the *change* in implied volatility).
- Architecture:
  ```
  Input (batch, 20, n_features)
  LSTM(64, return_sequences=True) -> LSTM(32) -> Dense(16, ReLU) -> Dense(1)  # IV change %
  ```
- Train and evaluate against the GARCH baseline (Phase 1).
- Export `iv_forecast_model.keras` and `iv_scaler.pkl`.

## Current state

Scoped — see [phase0](../phase0/phase0.md). Primary target is the daily
constant-maturity ATM IV change; per-strike change is the secondary target.
Design note and target-state diagram in `docs/objective_b_implementation.md`.

## Verification (planned)

Predicted IV change vs realized IV change on a held-out period.
