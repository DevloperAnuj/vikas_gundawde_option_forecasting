
# Plan.md (Updated) – Deep Learning for Option Premium Forecasting

## Phase 1: Environment Setup & Data Pipeline (Google Colab)
- [ ] Step 1.1: Initialize Google Colab notebook and install required data dependencies (`niftyterminal`, `nsefin`, `pandas`, `scikit-learn`, `py_vollib` for Greeks).
- [ ] Step 1.2: Fetch historical Nifty50 OHLCV data using `niftyterminal.get_index_historical_data()`.
- [ ] Step 1.3: Fetch Nifty options chain data (strike, implied volatility, open interest, lastPrice, optionType, expiry) using `nsefin.get_option_chain("NIFTY")`.
- [ ] Step 1.4: **Instead of merging row-by-row** – Keep options chain as the main table. Add a column `underlying_close` by mapping the OHLCV closing price to each option’s date (same date lookup).
- [ ] Step 1.5: Feature engineering:
    - Compute options Greeks (Delta, Gamma, Theta, Vega) using `py_vollib` or a custom Black‑Scholes function.
    - Add `time_to_expiry_years = (expiry_date - date).days / 365.0`.
    - Define target variable `premium` = `lastPrice` (or mid price if bid/ask available).
    - Optionally add `open_interest`, `implied_volatility`, `underlying_close`.
- [ ] Step 1.6: Filter for one option type (e.g., `optionType == 'CE'` for calls). For simplicity, focus on **ATM and near‑ATM strikes**.
- [ ] Step 1.7: Clean dataset – drop rows with missing premiums, negative time to expiry, unrealistic volatilities.
- [ ] Step 1.8: Normalize features using `sklearn.preprocessing.StandardScaler`. **Save the fitted scaler** as `scaler.pkl`.
- [ ] Step 1.9: **Save the list of feature column names** used during training as `feature_columns.pkl` (ensures consistent input order locally).
- [ ] Step 1.10: Split data into Training (70%), Validation (15%), Testing (15%). For LSTM, reshape into sequences (e.g., 10 time steps per strike/expiry group).
- [ ] Step 1.11: Verification – Confirm `scaler.pkl` and `feature_columns.pkl` are generated. Check that splits have no NaN and correct shapes.

## Phase 2: Model Training & Export (Google Colab)
- [ ] Step 2.1: Import `tensorflow.keras` and define a baseline **Multi‑Layer Perceptron (MLP)** with 2‑3 hidden layers (64, 32 neurons) and dropout for regularization.
- [ ] Step 2.2: Compile the model using `loss='mse'`, `optimizer='adam'`, and metrics `['mae', 'mse']`.
- [ ] Step 2.3: Configure callbacks – `EarlyStopping` (patience=10), `ReduceLROnPlateau`, and `ModelCheckpoint` to save best weights.
- [ ] Step 2.4: Train the model on the 70% training set, validate on 15% validation set (epochs up to 200, batch size 32).
- [ ] Step 2.5: Evaluate on the 15% test set – calculate MSE, MAE, R², and **MAPE** (Mean Absolute Percentage Error).
- [ ] Step 2.6: **Train a simple linear regression baseline** (using `sklearn.linear_model.LinearRegression`) on the same training data. Compare its test MSE/MAE with your deep learning model. Print a comparison table.
- [ ] Step 2.7: Plot training & validation loss curves using `matplotlib` and save as `training_history.png`.
- [ ] Step 2.8: Save the trained deep learning model using `model.save('option_model.keras')`.
- [ ] Step 2.9: Verification – Download `option_model.keras`, `scaler.pkl`, `feature_columns.pkl`, and `training_history.png` locally. Ensure file sizes are non‑zero.

## Phase 3: Local Environment & Data Cache Setup
- [ ] Step 3.1: Create local directory structure:
    ```
    option_premium_project/
    ├── model/
    │   ├── option_model.keras
    │   ├── scaler.pkl
    │   └── feature_columns.pkl
    ├── data/
    │   └── nifty_hist.csv
    ├── src/
    │   ├── utils.py
    │   ├── predictor.py
    │   └── chart.py
    ├── app.py
    └── requirements.txt
    ```
- [ ] Step 3.2: Create `requirements.txt` with: `streamlit pandas numpy tensorflow scikit-learn plotly yfinance nsepy py_vollib`.
- [ ] Step 3.3: Create and activate a Python virtual environment, then install dependencies (`pip install -r requirements.txt`).
- [ ] Step 3.4: Move the downloaded model, scaler, and feature columns into the `model/` directory.
- [ ] Step 3.5: Write a one‑off script to fetch the last 6 months of Nifty50 OHLCV data using `yfinance` (`^NSEI`) and save as `data/nifty_hist.csv`. If `yfinance` fails, fallback to `nsepy` or pre‑download from Colab.
- [ ] Step 3.6: Verification – Run `streamlit hello` to confirm Streamlit works. Then create a blank `app.py` and run `streamlit run app.py` – it should open a local web page with no errors.

## Phase 4: Local Inference Engine & Logic
- [ ] Step 4.1: Implement `src/utils.py`:
    - Load `scaler.pkl` and `feature_columns.pkl` using `pickle.load()`.
    - Function `normalize_input(user_dict)` that:
        - Converts user inputs into a DataFrame with columns exactly matching `feature_columns`.
        - Applies the scaler’s `transform()` method.
        - Returns a numpy array ready for prediction.
- [ ] Step 4.2: Implement `src/predictor.py`:
    - Load `option_model.keras` using `tensorflow.keras.models.load_model`.
    - Function `predict_premium(normalized_features)` that returns a float (predicted premium).
- [ ] Step 4.3: Implement `src/chart.py`:
    - Read `data/nifty_hist.csv` with `pandas`.
    - Generate an interactive candlestick chart using `plotly.graph_objects.Candlestick`.
    - Add a function `get_candlestick_figure()` that returns the Plotly figure object.
- [ ] Step 4.4: Verification – Create a temporary `test.py` script that:
    - Calls `utils.normalize_input()` with dummy data (e.g., `{'delta':0.5, 'gamma':0.02, ...}`).
    - Passes normalized array to `predictor.predict_premium()` and prints output.
    - Calls `chart.get_candlestick_figure()` and `fig.show()` to see the chart.
    - Fix any import or shape errors before proceeding.

## Phase 5: UI Implementation & Integration (Local)
- [ ] Step 5.1: Build `app.py` with Streamlit:
    - Sidebar: Collect user inputs – `current_underlying_price (S)`, `strike_price (K)`, `time_to_expiry_days`, `risk_free_rate`, `implied_volatility`, `open_interest`. (Greeks can be auto‑computed or input as separate fields.)
    - Use `src.utils.normalize_input()` to transform inputs into the feature array.
    - Call `src.predictor.predict_premium()` to get predicted premium.
- [ ] Step 5.2: Display the predicted premium prominently using `st.metric()`.
- [ ] Step 5.3: Render the candlestick chart from `src.chart.get_candlestick_figure()` using `st.plotly_chart()`.
- [ ] Step 5.4: **Overlay enhancement** – Add a horizontal line or scatter point on the chart at the latest date with the predicted premium value as an annotation (using Plotly `add_hline` or `add_annotation`).
- [ ] Step 5.5: Include a sidebar expander with **model performance metrics** (test MSE, MAE, MAPE) and a brief explanation of the input features.
- [ ] Step 5.6: Verification – Run `streamlit run app.py`. Test with different input values – confirm the prediction updates dynamically and the chart is interactive (zoom, pan). No crashes or shape mismatches.

## Additional Optional Steps (If Time Permits)
- [ ] Option A: Implement an LSTM or CNN‑LSTM version for time‑series volatility modelling (requires sequence reshaping in Phase 1).
- [ ] Option B: Add a comparison plot between predicted premium and Black‑Scholes premium on the same chart.
- [ ] Option C: Allow user to select between call and put (with separate models or a categorical feature).

## Final Deliverables Checklist
- [ ] Colab notebook with all code (data pipeline, training, baseline, export).
- [ ] Exported model files: `option_model.keras`, `scaler.pkl`, `feature_columns.pkl`.
- [ ] Local project folder with all source code and `requirements.txt`.
- [ ] A short report / `README.md` explaining how to run the project.
- [ ] Screen recording or screenshots of the working dashboard with candlestick chart and predictions.
