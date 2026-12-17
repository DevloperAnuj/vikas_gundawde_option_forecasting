# Objective 2 (b) — Calculate **change in implied volatility**

**Synopsis wording (§6):**

> *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Objective** | (b) — 2 of 4 |
| **Domain** | Deep learning · volatility forecasting |
| **Status** | Not implemented — planned |

## What it means

Implied volatility must be a **predicted output**, not only an input feature.
The model must estimate how IV changes from one period to the next:

```
target = IV_(t+1) − IV_t   (change in implied volatility)
```

The predicted IV change is then added to the current IV and fed into the
premium / time-value CNN-LSTM.

## Success criteria

- A dedicated volatility model (GARCH baseline + LSTM) predicts IV change.
- Predicted IV change feeds the premium model end-to-end.
- Reported improvement (or not) of premium MAPE with IV forecasting.

## Current state

IV is presently only a dashboard input slider plus a regime label. Design notes
already exist in [`docs/objective_b_implementation.md`](../../docs/objective_b_implementation.md).
