# Objective 2 (b) · Phase 3 — Integrated IV → premium pipeline

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6C |
| **Status** | Done |

## What we did

1. **`src/iv_forecast.py`** — loads the phase-2b per-strike MLP + scaler and exposes:
   - `predict_iv_change(iv, mon, days, is_call, dIV_past=0, ...)` → predicted next-day
     IV change (percentage points);
   - `predict_updated_iv(...)` → `(change, updated IV)`;
   - `latest_market_context()` → latest log-return / 21d vol / ATM IV from the
     committed data, used as sensible defaults for the market features.
2. **Dashboard Mode A / Mode B** (`app.py`) — a new **"Implied Volatility mode"**
   radio. Mode B predicts the IV change and feeds the **updated IV** into the Greeks,
   the Black-Scholes reference and the premium CNN-LSTM, and shows the predicted
   change explicitly.
3. **End-to-end verification** (`../tests/test_iv_forecast.py`) — compares the premium model's
   next-day **time-value** error using today's IV (Mode A) vs the forecast IV (Mode B),
   against the realised next-day time value from the market.

## Pipeline

```
recent market data ──► per-strike IV model ──► ΔIV (pp, +/-)
        IV_t  +  ΔIV  =  IV_(t+1)  ──►  CNN-LSTM premium model  ──►  premium (₹)
```

## Verification — premium MAPE with vs without IV forecasting

600 held-out contract-days (time-based test split), time-value error vs the realised
next-day value:

| Mode | MAE (₹) | MAPE |
|---|---|---|
| A — today's IV (no forecast) | 38.97 | 142.0% |
| **B — IV forecast** | **36.41** | **136.3%** |
| **Improvement** | **−2.56 (−6.6%)** | **−5.7 pp** |

Feeding the forecast IV moves the model's next-day time-value estimate **closer** to
the realised value (MAE −6.6%). The gain is modest — consistent with the phase-2b
finding that only ~21% of IV-change variance is predictable — but it is real and in
the right direction.

## Files / evidence

| Artifact | Location |
|---|---|
| IV-forecast module | `src/iv_forecast.py` |
| Dashboard Mode A/B | `app.py` |
| Verification result | `model/iv_premium_verification.json` |
| Runnable check | [`../tests/test_iv_forecast.py`](../tests/test_iv_forecast.py) |

## Verification

[`../tests/test_iv_forecast.py`](../tests/test_iv_forecast.py) → **PASSED**; Streamlit app boots cleanly headless (Mode A and
Mode B both wired).
