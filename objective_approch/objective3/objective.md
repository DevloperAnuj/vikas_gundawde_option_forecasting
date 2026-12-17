# Objective 3 (c) — **CNN-LSTM** to approximate option price

**Synopsis wording (§6):**

> *"To apply Convolution Neural Network Long Short-Term Memory (CNN-LSTM) to approximate change in option price."*

| | |
|---|---|
| **Objective** | (c) — 3 of 4 |
| **Domain** | Deep learning · sequence modelling |
| **Status** | Implemented |

## What it means

A hybrid **CNN + LSTM** network:

- the CNN detects local patterns / feature interactions across the 8 inputs;
- the LSTM captures how those patterns evolve over time for a given strike and
  expiry (sliding window of 10 time steps).

The network regresses the option value (here, the **time-value** target aligned
with objective (a)).

## Success criteria

- CNN-LSTM defined, compiled, trained and exported.
- Sequence windows of length 10 built per `(strike, expiry)` group.
- Test metrics (MSE, MAE, R², MAPE) reported.

## Key artifacts

- CNN-LSTM: `option_trading_colab_training.ipynb` cells 20–32
- Inference: `src/predictor.py`
- Models: six per-regime `model/option_model_<REGIME>.keras` (`CE`/`PE` × `ITM`/`ATM`/`OTM`),
  selected via `model/model_meta.json`; per-regime test metrics in `model/test_metrics.json`.

The CNN-LSTM is the same architecture for every regime — only the weights and the
matching per-regime scaler differ. Verified end-to-end by objective 1's
[`test_colab_option_training.py`](../objective1/tests/test_colab_option_training.py).
