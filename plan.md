# Plan.md (Updated) – Deep Learning for Option Premium Forecasting

> **Status (2026-12-18):** this is the *original* implementation plan, kept for
> provenance. **Phases 1–6 and 8 are complete; only Phase 7 (real-time feed) is
> open.** The steps below are left exactly as written and **unchecked** — they are
> the plan, not the status tracker. References to a single `option_model.keras` /
> `scaler.pkl`, and to CE-only or near-ATM data, are **pre-expansion**. Current
> status: `objective_implementation_summary.md` and `objective_approch/`.

| Phase | Focus | Status |
|:-----:|-------|--------|
| 1 | Environment setup & data pipeline | ✅ Done — real NSE bhavcopy |
| 2 | CNN-LSTM training & export | ✅ Done — six regime models |
| 3 | Local environment & data cache | ✅ Done |
| 4 | Local inference engine | ✅ Done |
| 5 | UI implementation & integration | ✅ Done |
| 6 | Volatility forecasting (IV change) | ✅ Done — GARCH + LSTM + per-strike MLP |
| 7 | Real-time data integration | ❌ Not done — manual inputs only |
| 8 | Performance dashboard & reporting | ✅ Done |

**Alignment with Ph.D. Synopsis Objectives:**
| Objective | Description | Addressed In |
|-----------|-------------|-------------|
| (a) | Greeks as input for time value | Phase 1, 4, 5 |
| (b) | Calculate change in implied volatility | **Phase 6 (NEW)** |
| (c) | CNN-LSTM to approximate option price | Phase 2, 4 |
| (d) | Comparison with existing models | Phase 2, 5 |
| — | Separate Call & Put models | Phase 1, 2 (updated) |
| — | ITM/OTM/ATM handling | Phase 1, 2 (updated) |
| — | Real-time data validation | **Phase 7 (NEW)** |

---

## Phase 1: Environment Setup & Data Pipeline (Google Colab)

- [ ] Step 1.1: Initialize Google Colab notebook and install required data dependencies (`niftyterminal`, `nsefin`, `pandas`, `scikit-learn`, `py_vollib` for Greeks).
- [ ] Step 1.2: Fetch historical Nifty50 OHLCV data using `niftyterminal.get_index_historical_data()`.
- [ ] Step 1.3: Fetch Nifty options chain data (strike, implied volatility, open interest, lastPrice, optionType, expiry) using `nsefin.get_option_chain("NIFTY")`.
- [ ] Step 1.4: **Instead of merging row-by-row** – Keep options chain as the main table. Add a column `underlying_close` by mapping the OHLCV closing price to each option's date (same date lookup).
- [ ] Step 1.5: Feature engineering:
    - Compute options Greeks (Delta, Gamma, Theta, Vega) using `py_vollib` or a custom Black-Scholes function.
    - Add `time_to_expiry_years = (expiry_date - date).days / 365.0`.
    - Define target variable `premium` = `lastPrice` (or mid price if bid/ask available).
    - Add `open_interest`, `implied_volatility`, `underlying_close`.
- [ ] Step 1.6: **Data collection — BOTH Call (CE) and Put (PE):**
    - Collect CE and PE options chain data separately.
    - Add a categorical feature `optionType` (0 for CE, 1 for PE) so a single unified model can handle both, OR prepare separate datasets for two independent models.
- [ ] Step 1.7: **Data collection — FULL strike range (ITM, ATM, OTM):**
    - Do NOT filter only near-ATM strikes. Include all strikes from deep ITM to deep OTM.
    - Add a categorical feature `moneyness_bucket`: ITM (intrinsic > 0), ATM (|S-K| < 0.5% of S), OTM (intrinsic = 0).
    - This enables the model to learn volatility smile/skew across the full surface.
- [ ] Step 1.8: Clean dataset – drop rows with missing premiums, negative time to expiry, unrealistic volatilities (IV > 200%).
- [ ] Step 1.9: Normalize features using `sklearn.preprocessing.StandardScaler`. **Save the fitted scaler** as `scaler.pkl`.
- [ ] Step 1.10: **Save the list of feature column names** used during training as `feature_columns.pkl` (ensures consistent input order locally).
- [ ] Step 1.11: Split data into Training (70%), Validation (15%), Testing (15%). For LSTM, reshape into sequences (e.g., 10 time steps per strike/expiry group).
- [ ] Step 1.12: Verification – Confirm `scaler.pkl` and `feature_columns.pkl` are generated. Check that splits have no NaN and correct shapes.

---

## Phase 2: Model Training & Export — Premium Prediction (Google Colab)

**Addresses: Objective (c) — CNN-LSTM for option price, Objective (d) — Comparison**

- [ ] Step 2.1: Import `tensorflow.keras` and define a baseline **Multi-Layer Perceptron (MLP)** with 2-3 hidden layers (64, 32 neurons) and dropout for regularization.
- [ ] Step 2.2: Define the **CNN-LSTM architecture**:
    ```
    Input: (batch_size, sequence_length=10, features=8)
    Conv1D(64, kernel=3, causal, ReLU)
    Conv1D(32, kernel=3, causal, ReLU)
    MaxPooling1D(pool=2)
    Dropout(0.2)
    LSTM(64, return_sequences=True)
    LSTM(32)
    Dropout(0.2)
    Dense(32, ReLU)
    Dense(16, ReLU)
    Dense(1)  → predicted premium
    ```
- [ ] Step 2.3: Compile the model using `loss='mse'`, `optimizer='adam'`, and metrics `['mae', 'mse']`.
- [ ] Step 2.4: Configure callbacks – `EarlyStopping` (patience=15), `ReduceLROnPlateau`, and `ModelCheckpoint` to save best weights.
- [ ] Step 2.5: Train the model on the 70% training set, validate on 15% validation set (epochs up to 200, batch size 32).
- [ ] Step 2.6: Evaluate on the 15% test set – calculate MSE, MAE, R², and **MAPE** (Mean Absolute Percentage Error).
- [ ] Step 2.7: **Train separate models (if needed):**
    - Option A: Train one unified model with `optionType` and `moneyness_bucket` as categorical features.
    - Option B: Train 6 separate models — CE-ITM, CE-ATM, CE-OTM, PE-ITM, PE-ATM, PE-OTM — and compare which approach yields lower error.
- [ ] Step 2.8: **Train a simple linear regression baseline** (using `sklearn.linear_model.LinearRegression`) on the same training data. Compare its test MSE/MAE with your deep learning model. Print a comparison table.
- [ ] Step 2.9: **Black-Scholes comparison:** Compute Black-Scholes premium for every test sample and calculate MAPE improvement of CNN-LSTM over B-S.
- [ ] Step 2.10: Plot training & validation loss curves using `matplotlib` and save as `training_history.png`.
- [ ] Step 2.11: Save the trained deep learning model(s) using `model.save('option_model.keras')`.
- [ ] Step 2.12: **Record test-set metrics** (MSE, MAE, MAPE, R²) for both CNN-LSTM and Linear Regression. Save these as a JSON file `test_metrics.json` to be loaded later by the Streamlit dashboard.
- [ ] Step 2.13: Verification – Download `option_model.keras`, `scaler.pkl`, `feature_columns.pkl`, `test_metrics.json`, and `training_history.png` locally. Ensure file sizes are non-zero.

---

## Phase 3: Local Environment & Data Cache Setup

- [ ] Step 3.1: Create local directory structure:
    ```
    option_premium_project/
    ├── model/
    │   ├── option_model.keras
    │   ├── scaler.pkl
    │   ├── feature_columns.pkl
    │   └── test_metrics.json
    ├── data/
    │   ├── nifty_hist.csv
    │   └── live_feed.py
    ├── src/
    │   ├── utils.py
    │   ├── predictor.py
    │   ├── chart.py
    │   └── iv_forecast.py        ← NEW
    ├── app.py
    └── requirements.txt
    ```
- [ ] Step 3.2: Create `requirements.txt` with: `streamlit pandas numpy tensorflow scikit-learn plotly yfinance nsepy py_vollib arch (for GARCH) scipy`.
- [ ] Step 3.3: Create and activate a Python virtual environment, then install dependencies (`pip install -r requirements.txt`).
- [ ] Step 3.4: Move the downloaded model, scaler, feature columns, and test metrics into the `model/` directory.
- [ ] Step 3.5: Write a one-off script to fetch the last 6 months of Nifty50 OHLCV data using `yfinance` (`^NSEI`) and save as `data/nifty_hist.csv`. If `yfinance` fails, fallback to `nsepy` or pre-download from Colab.
- [ ] Step 3.6: Verification – Run `streamlit hello` to confirm Streamlit works. Then create a blank `app.py` and run `streamlit run app.py` – it should open a local web page with no errors.

---

## Phase 4: Local Inference Engine & Logic

**Addresses: Objective (a) — Greeks as input, Objective (c) — CNN-LSTM inference**

- [ ] Step 4.1: Implement `src/utils.py`:
    - Load `scaler.pkl` and `feature_columns.pkl` using `pickle.load()`.
    - Function `black_scholes_greeks(S, K, T, r, sigma, option_type)` that computes Delta, Gamma, Theta, Vega.
    - Function `normalize_input(user_dict)` that:
        - Converts user inputs into a DataFrame with columns exactly matching `feature_columns`.
        - Applies the scaler's `transform()` method.
        - Returns a numpy array ready for prediction.
- [ ] Step 4.2: Implement `src/predictor.py`:
    - Load `option_model.keras` using `tensorflow.keras.models.load_model`.
    - Function `predict_premium(normalized_features)` that returns a float (predicted premium).
    - Handle both unified model (single artifact) and separate models (CE/PE, ITM/ATM/OTM).
- [ ] Step 4.3: Implement `src/chart.py`:
    - Read `data/nifty_hist.csv` with `pandas`.
    - Generate an interactive candlestick chart using `plotly.graph_objects.Candlestick`.
    - Add a function `get_candlestick_figure()` that returns the Plotly figure object.
    - Overlay predicted premium annotation and strike price line.
- [ ] Step 4.4: Verification – Create a temporary `test.py` script that:
    - Calls `utils.normalize_input()` with dummy data (e.g., `{'delta':0.5, 'gamma':0.02, ...}`).
    - Passes normalized array to `predictor.predict_premium()` and prints output.
    - Calls `chart.get_candlestick_figure()` and `fig.show()` to see the chart.
    - Fix any import or shape errors before proceeding.

---

## Phase 5: UI Implementation & Integration (Local)

**Addresses: Objective (a) — Greeks & time value display, Objective (d) — B-S comparison**

- [ ] Step 5.1: Build `app.py` with Streamlit:
    - Sidebar: Collect user inputs – `current_underlying_price (S)`, `strike_price (K)`, `time_to_expiry_days`, `risk_free_rate`, `implied_volatility`, `open_interest`, `option_type (CE/PE)`.
    - Auto-compute Greeks using `src.utils.black_scholes_greeks()`.
    - Use `src.utils.normalize_input()` to transform inputs into the feature array.
    - Call `src.predictor.predict_premium()` to get predicted premium.
- [ ] Step 5.2: Display the predicted premium prominently using `st.metric()`.
- [ ] Step 5.3: **Show Time Value breakdown** (Objective a):
    - Display "Intrinsic Value vs Time Value" decomposition.
    - Show that the model has learned to separate time value from intrinsic value.
- [ ] Step 5.4: Render the candlestick chart from `src.chart.get_candlestick_figure()` using `st.plotly_chart()`.
- [ ] Step 5.5: **Black-Scholes comparison panel** (Objective d):
    - Compute B-S reference price in real-time.
    - Show percentage deviation (`CNN-LSTM is X.X% above/below B-S`).
    - Show Premium vs Strike payoff diagram with both B-S curve and CNN-LSTM marker.
- [ ] Step 5.6: Include a sidebar expander with **model performance metrics** loaded from `test_metrics.json`:
    - Display actual test-set MSE, MAE, MAPE, R² (no longer placeholder text).
- [ ] Step 5.7: Include a **reasoning panel** that explains the prediction:
    - Moneyness classification (ITM/ATM/OTM)
    - Greeks contribution interpretation
    - IV regime analysis (Low/Normal/High)
    - Open Interest signal
    - CNN-LSTM vs B-S gap reasoning
- [ ] Step 5.8: Verification – Run `streamlit run app.py`. Test with different input values – confirm the prediction updates dynamically and the chart is interactive (zoom, pan). No crashes or shape mismatches.

---

## Phase 6: Volatility Forecasting Model — IV Change Prediction (NEW)

**Addresses: Objective (b) — Calculate change in implied volatility**

This is the missing objective. Currently IV is only an input feature. We need a separate model that **predicts IV change** as its output.

### 6A — GARCH Volatility Model (Statistical Baseline)

- [ ] Step 6.1: In a new Colab notebook `volatility_forecast_colab.ipynb`, fetch 3+ years of Nifty50 daily returns from yfinance.
- [ ] Step 6.2: Fit a **GARCH(1,1) model** using the `arch` library on historical log-returns:
    ```python
    from arch import arch_model
    model = arch_model(returns, vol='Garch', p=1, q=1)
    fitted = model.fit(update_freq=5)
    ```
- [ ] Step 6.3: Generate **1-step-ahead volatility forecast** and compare with actual realized volatility.
- [ ] Step 6.4: Compute forecast error metrics (RMSE, MAE) for GARCH baseline.

### 6B — LSTM Volatility Forecast (Deep Learning Approach)

- [ ] Step 6.5: Build a sequence dataset from historical data:
    - Input features (window of 20 days): log returns, volume change, open interest change, put-call ratio, previous IV.
    - Target: `IV_t+1 - IV_t` (the CHANGE in implied volatility).
- [ ] Step 6.6: Define an LSTM model for volatility forecasting:
    ```
    Input: (batch_size, sequence_length=20, n_features)
    LSTM(64, return_sequences=True)
    LSTM(32)
    Dense(16, ReLU)
    Dense(1)  → predicted IV change (%)
    ```
- [ ] Step 6.7: Train the LSTM volatility model and evaluate against GARCH baseline.
- [ ] Step 6.8: Save the trained volatility model as `iv_forecast_model.keras` and its scaler as `iv_scaler.pkl`.

### 6C — Integrated Pipeline

- [ ] Step 6.9: Create `src/iv_forecast.py` – a local inference module that:
    - Loads `iv_forecast_model.keras` and `iv_scaler.pkl`.
    - Function `predict_iv_change(historical_window)` returns the predicted IV change %.
- [ ] Step 6.10: **Integrate with premium prediction** – The Streamlit dashboard now has two modes:
    - **Mode A (Manual IV):** User inputs IV directly (current behavior).
    - **Mode B (Auto-forecast IV):** System predicts IV from recent market data, then feeds predicted IV into the CNN-LSTM premium model.
- [ ] Step 6.11: **Full pipeline diagram:**
    ```
    Historical Returns + Options Data
            │
            ▼
    LSTM Volatility Model ──→ Predicted IV Change (+X.X%)
            │
            ▼
    Updated IV = Current IV + Predicted Change
            │
            ▼
    CNN-LSTM Premium Model ──→ Predicted Premium (₹)
    ```
- [ ] Step 6.12: Verification – Compare end-to-end prediction accuracy with and without IV forecasting. Measure if IV forecast improves premium MAPE.

---

## Phase 7: Real-Time Data Integration & Validation (NEW)

**Addresses: Synopsis requirement — "real time data will be applied for validation"**

- [ ] Step 7.1: Implement `data/live_feed.py`:
    - Use `yfinance` or NSE WebSocket to fetch live Nifty50 spot price.
    - Use NSE option chain API to fetch live IV, OI, and last traded prices for the selected strike.
    - Auto-populate the Streamlit dashboard sidebar with live data.
- [ ] Step 7.2: Add a **"Refresh Live Data"** button in the dashboard that:
    - Fetches latest Nifty50 spot price.
    - Fetches latest options chain data for the selected strike and expiry.
    - Updates all input fields automatically.
- [ ] Step 7.3: Add **real-time prediction logging**:
    - Log each prediction (timestamp, inputs, predicted premium, actual premium at expiry if available).
    - Build a feedback loop to measure model accuracy over time.
- [ ] Step 7.4: Verification – Run dashboard with live data feed. Confirm predictions update with market movements. Compare live predictions against actual traded premiums.

---

## Phase 8: Model Performance Dashboard & Reporting (NEW)

**Addresses: Model metrics display (currently placeholders in dashboard)**

- [ ] Step 8.1: Load `test_metrics.json` in the Streamlit dashboard sidebar to display actual metrics instead of placeholder text.
- [ ] Step 8.2: Add a **Model Performance tab** with:
    - Test-set comparison table (CNN-LSTM vs Linear Regression vs Black-Scholes).
    - Training history plot (loss curves).
    - Error distribution histogram (predicted vs actual).
- [ ] Step 8.3: Add **per-segment performance breakdown**:
    - Metrics for CE vs PE separately.
    - Metrics for ITM vs ATM vs OTM separately.
    - Metrics by time-to-expiry bucket (0-7d, 8-30d, 31-90d).
- [ ] Step 8.4: Generate a downloadable HTML/PDF report from the dashboard summarizing model performance.

---

## Final Deliverables Checklist

- [ ] Colab notebook #1 – Data pipeline + CNN-LSTM premium model training (Phases 1-2).
- [ ] Colab notebook #2 – Volatility forecasting model training (Phase 6).
- [ ] Exported model files: `option_model.keras`, `scaler.pkl`, `feature_columns.pkl`, `test_metrics.json`.
- [ ] Exported IV forecast model: `iv_forecast_model.keras`, `iv_scaler.pkl`.
- [ ] Local project folder with all source code (`src/`, `data/`, `model/`) and `requirements.txt`.
- [ ] `src/iv_forecast.py` – IV change prediction module for Objective (b).
- [ ] `data/live_feed.py` – Real-time data feed for the synopsis validation requirement (Phase 7); **not** part of objectives (a)–(d).
- [ ] Streamlit dashboard (`app.py`) with:
    - ✅ Greeks as input with time value breakdown (Objective a)
    - ✅ IV auto-forecast mode (Objective b)
    - ✅ CNN-LSTM premium prediction (Objective c)
    - ✅ B-S comparison + LR baseline comparison (Objective d)
    - ✅ CE/PE support
    - ✅ Full moneyness range (ITM/ATM/OTM)
    - ✅ Actual performance metrics (no placeholders)
    - ❌ Real-time data feed (Phase 7 — not done)
- [ ] Updated README.md explaining how to run all components.
- [ ] Screen recording or screenshots of the working dashboard with all features.
