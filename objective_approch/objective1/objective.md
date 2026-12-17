# Objective 1 (a) — Greeks as input to find approximate **time value**

**Synopsis wording (§6):**

> *"To apply deep learning approach using option greeks as input to find approximate time value in the option premium."*

| | |
|---|---|
| **Objective** | (a) — 1 of 4 |
| **Domain** | Deep learning · option pricing |
| **Status** | Implemented — real NSE bhavcopy data, six CE/PE × ITM/ATM/OTM models |

## What it means

The option Greeks (Delta, Gamma, Theta, Vega) must be **inputs** to the deep
learning model, and the model must learn to approximate the **time value** of
the premium:

```
time value = premium − intrinsic value
intrinsic  = max(S − K, 0)  for a call (CE)
           = max(K − S, 0)  for a put  (PE)
```

So the target of the neural network is the *time-value* component, not the raw
premium. This is different from simply subtracting intrinsic after the fact.

## Success criteria

- Delta, Gamma, Theta, Vega appear in the model's input feature vector.
- The training target is `time_value`, not `premium`.
- The dashboard reports the model's time-value output and the premium built from
  it (`premium = time value + intrinsic`).

## Key artifacts

- `option_trading_colab_training.ipynb` — target & Greeks
- `src/utils.py` — `black_scholes_greeks()`
- `src/predictor.py` — inference + `model_target()`
- `app.py` — Greeks panel + time-value breakdown
- `model/model_meta.json` — declares the model target
- `tests/test_greeks.py` — validates the Black-Scholes-derived Greeks/IV ([phase6](phase6/phase6.md))

## Runnable checks

```bash
# notebook end-to-end (data, Greeks, six regime models, export)
.venv/Scripts/python objective_approch/objective1/tests/test_colab_option_training.py

# Black-Scholes Greeks / IV derivation (gap #4)
.venv/Scripts/python objective_approch/objective1/tests/test_greeks.py
```
