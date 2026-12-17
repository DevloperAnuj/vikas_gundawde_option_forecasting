# Objective 2 (b) · Phase 3 — Integrated IV → premium pipeline

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6C |
| **Status** | Planned |

## Planned work

- `src/iv_forecast.py` — load `iv_forecast_model.keras` + `iv_scaler.pkl`;
  `predict_iv_change(historical_window)` returns the predicted IV change %.
- Dashboard gains two modes:
  - **Mode A (manual IV)** — current behaviour.
  - **Mode B (auto-forecast IV)** — predicted IV change feeds the CNN-LSTM
    premium/time-value model.
- End-to-end pipeline:
  ```
  Historical returns + options data
        -> LSTM volatility model -> Predicted IV change (+X%)
        -> Updated IV = current IV + change
        -> CNN-LSTM premium model -> Predicted premium (₹)
  ```

## Current state

Scoped — see [phase0](../phase0/phase0.md). Depends on Phases 1–2.

## Verification (planned)

Compare premium MAPE with vs without IV forecasting.
