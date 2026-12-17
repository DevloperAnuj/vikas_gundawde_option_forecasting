# Objective Implementation Summary — Deep Learning for Option Premium Forecasting

> **Status note (2026-12-18):** this assessment has been updated to the **shipped**
> state — all four objectives are complete, with **six per-regime models**
> (`option_model_<REGIME>.keras`, CE/PE × ITM/ATM/OTM) selected via
> `model_meta.json`, plus the objective (b) volatility models. The canonical
> phase-by-phase record lives in `objective_approch/`.

**Ph.D. Synopsis:** Shivaji University, Kolhapur  
**Research Scholar:** Mr. Vikas B. Gundavade  
**Research Guide:** Dr. S.R. Patil  
**Project Title:** *Deep Learning Approach for Option Premium Forecasting*

---

## Table of Contents

1. [Objective (a) — Greeks as Input for Time Value](#objective-a--greeks-as-input-for-time-value)
2. [Objective (b) — Calculate Change in Implied Volatility](#objective-b--calculate-change-in-implied-volatility)
3. [Objective (c) — CNN-LSTM to Approximate Option Price](#objective-c--cnn-lstm-to-approximate-option-price)
4. [Objective (d) — Comparison with Existing Models](#objective-d--comparison-with-existing-models)
5. [Overall Completion Summary](#overall-completion-summary)
6. [Synopsis Items — status](#synopsis-items--status)

---

## Objective (a) — Greeks as Input for Time Value

> *"To apply deep learning approach using option Greeks as input to find approximate time value in the option premium."*

**Status: ✅ 100% IMPLEMENTED**

### How We Achieved This

| Component | Implementation | File & Line |
|-----------|---------------|-------------|
| **Black-Scholes Greeks computation** | Function `black_scholes_greeks()` computes Delta, Gamma, Theta, Vega from spot price, strike, time-to-expiry, risk-free rate, and implied volatility | [`src/utils.py:59-106`](src/utils.py:59) |
| **Greeks for training data** | Function `bs_greeks()` computes Greeks for every row in the options chain dataset during Colab training | [`option_trading_colab_training.ipynb:345-385`](option_trading_colab_training.ipynb:345) |
| **Auto-compute Greeks from dashboard** | When user checks "Auto-compute Greeks from B-S", Greeks are derived from raw market inputs (S, K, T, r, σ) | [`app.py:135-141`](app.py:135) |
| **Manual Greek entry** | Users can also manually input Delta, Gamma, Theta, Vega values | [`app.py:100-105`](app.py:100) |
| **Greeks displayed as features** | All 4 Greeks are shown as metrics and included in the feature input table | [`app.py:147-151`](app.py:147) |
| **Time value breakdown** | The dashboard separates premium into Intrinsic Value vs Time Value, showing the exact time-value component the model captures | [`app.py:348-384`](app.py:348) |
| **Greeks as model features** | Delta, Gamma, Theta, Vega are features #1-4 in the 8-feature input vector | [`option_trading_colab_training.ipynb:457-461`](option_trading_colab_training.ipynb:457) |
| **Greeks interpretation panel** | Each Greek's contribution to the premium is explained in plain language with visual bars | [`app.py:387-428`](app.py:387) |

### Architecture Flow

```
User Input (S, K, T, r, σ)
        │
        ▼
black_scholes_greeks() ──→ Delta, Gamma, Theta, Vega
        │
        ▼
Feature Dictionary (8 features including Greeks)
        │
        ▼
normalize_input() ──→ Scaler transform
        │
        ▼
CNN-LSTM Model ──→ Predicted Premium
        │
        ▼
Time Value = Premium - Intrinsic Value (displayed in UI)
```

---

## Objective (b) — Calculate Change in Implied Volatility

> *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

**Status: ✅ 100% IMPLEMENTED**

### IV as an input (original baseline)

| Component | Implementation | File & Line |
|-----------|---------------|-------------|
| **IV as input feature** (#6) | Implied Volatility is one of the 8 features fed into the CNN-LSTM model | [`option_trading_colab_training.ipynb:458-460`](option_trading_colab_training.ipynb:458) |
| **IV user input in dashboard** | Users can set Implied Volatility via a slider (1%–100%) | [`app.py:85-88`](app.py:85) |
| **IV regime analysis** | The dashboard classifies IV as Low (<12%), Normal (12-20%), or High (>20%) with explanations | [`app.py:436-454`](app.py:436) |
| **IV impact on premium** | Vega sensitivity analysis shows how IV changes affect premium | [`app.py:419-428`](app.py:419) |

### IV as the target (objective (b) completed)

The synopsis requires IV to be the **target/output** — the *change* in IV, not just
an input. This is now built (objective 2 in `objective_approch/`):

- **Data** — constant-maturity ~30-day ATM IV via Black-Scholes inversion +
  term-structure interpolation + a CE/PE agreement filter; plus a per-strike
  vectorised inversion panel (207,919 liquid rows).
- **GARCH(1,1) baseline** — μ=0.0943, α=0.1679, β=0.7552, persistence 0.923;
  `corr(ATM IV, GARCH vol) = 0.706`.
- **Daily IV-change LSTM** — honest **null result**: MAE 0.663 ≈ random walk 0.656;
  daily IV change is effectively unpredictable.
- **Per-strike IV-change MLP** — positive: **R² 0.210, RMSE 6.55 vs RW 7.37 (−11%)**,
  direction 56%, and beats ridge (0.185).
- **End-to-end** — feeding the IV forecast into the premium model improves premium
  **MAPE 142% → 136%**; dashboard exposes Mode A (today's IV) vs Mode B (forecast IV).

---

## Objective (c) — CNN-LSTM to Approximate Option Price

> *"To apply Convolution Neural Network Long Short-Term Memory (CNN-LSTM) to approximate change in option price."*

**Status: ✅ 100% IMPLEMENTED**

### How We Achieved This

| Component | Implementation | File & Line |
|-----------|---------------|-------------|
| **CNN-LSTM architecture** | Conv1D(64, kernel=3, causal) → Conv1D(32, kernel=3, causal) → MaxPooling1D(pool=2) → Dropout(0.2) → LSTM(64, return_sequences=True) → LSTM(32) → Dropout(0.2) → Dense(32, ReLU) → Dense(16, ReLU) → Dense(1) | [`option_trading_colab_training.ipynb:580-602`](option_trading_colab_training.ipynb:580) |
| **Model compilation** | Adam optimizer (lr=0.001), MSE loss, MAE metric | [`option_trading_colab_training.ipynb:624-628`](option_trading_colab_training.ipynb:624) |
| **Training callbacks** | EarlyStopping(patience=15), ReduceLROnPlateau(factor=0.5, patience=7), ModelCheckpoint | [`option_trading_colab_training.ipynb:630-643`](option_trading_colab_training.ipynb:630) |
| **Training execution** | Up to 200 epochs, batch size=32, 70/15/15 train/val/test split | [`option_trading_colab_training.ipynb:662-669`](option_trading_colab_training.ipynb:662) |
| **Sequence generation** | Sliding window of 10 time-steps per strike/expiry group | [`option_trading_colab_training.ipynb:498-527`](option_trading_colab_training.ipynb:498) |
| **Sequence length consistency** | `SEQ_LEN = 10` maintained across training and inference | [`src/predictor.py:17`](src/predictor.py:17) |
| **Model loading for inference** | `_load_model()` lazily loads the regime model from `model_meta.json` (`option_model_<REGIME>.keras`) | [`src/predictor.py`](src/predictor.py) |
| **Prediction function** | `predict_premium()` replicates the feature vector across SEQ_LEN time-steps and runs inference | [`src/predictor.py:37-58`](src/predictor.py:37) |
| **Model artifact** | Six per-regime models + `scalers.pkl` + `model_meta.json` | [`model/`](model/) |
| **Training history** | Loss (MSE) and MAE curves saved as PNG | [`training_history.png`](training_history.png) |

### Model Architecture Diagram

```
Input: (batch_size, sequence_length=10, features=8)
         │
    ┌────▼─────────────────────────────────┐
    │  Conv1D(64 filters, kernel=3, causal) │  ← detects local feature interactions
    │  Conv1D(32 filters, kernel=3, causal) │  ← refines patterns
    │  MaxPooling1D(pool=2)                 │  ← dimensionality reduction
    │  Dropout(0.2)                         │
    └────────────────┬─────────────────────┘
                     │
    ┌────────────────▼─────────────────────┐
    │  LSTM(64 units, return_sequences=True)│  ← learns temporal dependencies
    │  LSTM(32 units)                       │  ← final sequence encoding
    │  Dropout(0.2)                         │
    └────────────────┬─────────────────────┘
                     │
    ┌────────────────▼─────────────────────┐
    │  Dense(32, ReLU)                      │
    │  Dense(16, ReLU)                      │
    │  Dense(1)                             │  ← predicted time value (₹)
    └──────────────────────────────────────┘
```

### Inference Flow

```
User Market Inputs ──→ normalize_input() ──→ (1, 8) feature vector
                                                    │
                                           np.tile(..., SEQ_LEN, 1)
                                                    │
                                              (10, 8) sequence
                                                    │
                                           seq[np.newaxis, ...]
                                                    │
                                           (1, 10, 8) tensor
                                                    │
                                           model.predict()
                                                    │
                                           Predicted Time Value (₹)
```

---

## Objective (d) — Comparison with Existing Models

> *"To compare the results with existing models by computing volatilities."*

**Status: ✅ 100% IMPLEMENTED**

### How We Achieved This

#### A. Linear Regression Baseline (in Colab)

| Component | Implementation | File & Line |
|-----------|---------------|-------------|
| **Linear Regression model** | Trained on the same data (sequences flattened via mean across time-steps) | [`option_trading_colab_training.ipynb:718-726`](option_trading_colab_training.ipynb:718) |
| **Comparison metrics** | MSE, MAE, R², MAPE computed for both models | [`option_trading_colab_training.ipynb:689-700, 728-732`](option_trading_colab_training.ipynb:689) |
| **Comparison table** | Side-by-side printed output | [`option_trading_colab_training.ipynb:733-739`](option_trading_colab_training.ipynb:733) |
| **Improvement calculation** | `CNN-LSTM MSE improvement over Linear Regression: X.X%` | [`option_trading_colab_training.ipynb:741-742`](option_trading_colab_training.ipynb:741) |

#### B. Black-Scholes Comparison (in Streamlit Dashboard)

| Component | Implementation | File & Line |
|-----------|---------------|-------------|
| **Black-Scholes reference price** | Computed in real-time using the same inputs | [`app.py:201-217`](app.py:201) |
| **Percentage deviation** | `+X.X% vs B-S` shown as a delta metric | [`app.py:211-216`](app.py:211) |
| **CNN-LSTM vs B-S gap analysis** | Detailed reasoning for why the model differs from B-S (high IV, ATM effects, OI pressure, near-expiry dynamics) | [`app.py:467-492`](app.py:467) |
| **Premium vs Strike payoff diagram** | B-S curve plotted across 60 strikes with CNN-LSTM prediction overlaid as a marker | [`app.py:261-309`](app.py:261) |
| **Fallback B-S display** | If model artifacts are missing, B-S is shown as a fallback | [`app.py:224-234`](app.py:224) |

#### C. Visual Comparison

| Component | Implementation | File |
|-----------|---------------|------|
| **Training history plots** | MSE Loss and MAE curves for train/validation | [`training_history.png`](training_history.png) |
| **Candlestick chart with prediction** | Nifty50 price chart with predicted premium annotation and strike line | [`src/chart.py:32-100`](src/chart.py:32) |

### Comparison Output Example

```
=== Model Comparison (Test Set) ===
Metric      Linear Reg      CNN-LSTM
------------------------------------------
MSE             XXX.XXXX        XX.XXXX
MAE             XX.XXXX         X.XXXX
R²              X.XXXX          X.XXXX
MAPE (%)        XX.XX           X.XX

CNN-LSTM MSE improvement over Linear Regression: XX.X%
```

---

## Overall Completion Summary

| Objective | Description | Status | Completion |
|:---------:|-------------|:------:|:----------:|
| **(a)** | Greeks as input for time value | ✅ Fully Implemented | **100%** |
| **(b)** | Calculate change in implied volatility | ✅ Fully Implemented (GARCH + LSTM + per-strike MLP, dashboard Mode B) | **100%** |
| **(c)** | CNN-LSTM to approximate option price | ✅ Fully Implemented | **100%** |
| **(d)** | Comparison with existing models | ✅ Fully Implemented | **100%** |

**Overall Project Completion against Ph.D. Objectives: 100%**

---

## Synopsis Items — status

Beyond the four core objectives, the synopsis lists extra requirements. **Four of
five are now implemented; only the live-data feed remains open.**

### 1. Separate Models for Call and Put — ✅ Done

> Synopsis: *"Each model is trained separately on call and put option separately."*

- Six **per-regime** models are shipped: `CE`/`PE` × `ITM`/`ATM`/`OTM`
  (`model/option_model_<REGIME>.keras`), each with its own scaler, routed by
  `model_meta.json`.

### 2. Separate ITM / OTM / ATM Handling — ✅ Done

> Synopsis: *"Each model is trained separately on call and put option separately for ITM, OTM and ATM."*

- The regime split is the `ITM`/`ATM`/`OTM` separation (`atm_band = 0.01`), so full
  strike coverage is now trained, not just near-ATM.

### 3. Model Performance Metrics in Dashboard — ✅ Done

> Synopsis: *"Evaluation metrics like accuracy and precision in prediction."*

- The *Model Performance* panel loads `model/test_metrics.json` and renders the
  per-regime CNN-LSTM vs Linear-Regression table (MSE, MAE, R², MAPE) — no
  placeholders.

### 4. Real-Time Data Validation — ❌ Still open

> Synopsis: *"In the later stage for validation purpose the real time data will be applied for validation."*

- The dashboard still uses **manually entered inputs** (plus historical bhavcopy),
  not a live feed.
- **What's needed:** a live NSE API/WebSocket feed to auto-populate current market conditions.

### 5. PE (Put) Training Data — ✅ Done

- Put options are part of the real NSE bhavcopy dataset
  (`data/nifty_options_real.parquet`, 817,667 rows) and have their own three regime models.

---

## Summary

| Area | Status |
|------|--------|
| **Core objective (a)** — Greeks as input | ✅ Complete |
| **Core objective (b)** — IV change calculation | ✅ Complete — GARCH + LSTM + per-strike MLP |
| **Core objective (c)** — CNN-LSTM architecture | ✅ Complete |
| **Core objective (d)** — Model comparison | ✅ Complete |
| **CE + PE separate models** | ✅ Done (six regimes) |
| **ITM/OTM/ATM separation** | ✅ Done (six regimes) |
| **Metrics in dashboard** | ✅ Real metrics loaded |
| **Real-time data feed** | ❌ Still open |
