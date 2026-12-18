# Objective 1 (a) · Phase 1 — Data pipeline & Greeks as inputs

> **Objective:** *"To apply deep learning approach using option greeks as input to find approximate time value in the option premium."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 1 |
| **Status** | Done |

## What we did

- Fetched Nifty50 OHLCV via `yfinance` (`^NSEI`) — 494 daily rows / 2 years → `data/nifty_hist_2y.csv`.
- Fetched the live NSE NIFTY option chain via `nsepython` — 1,087 real rows (CE + PE) with price and open interest; IV is recovered by **inverting Black-Scholes** because the NSE feed does not expose IV → `data/nse_option_chain_snapshot.csv`.
- Built the historical training set from the **real NSE F&O bhavcopy archive** (~817k rows over ~2 years, all strikes/expiries) → `data/nifty_options_real.parquet`. IV and Greeks are derived from `lastPrice` via Black-Scholes (see [phase6](../phase6/phase6.md)).
- Computed Greeks — Delta, Gamma, Theta, Vega — from (S, K, T, r, IV) with a shared Black-Scholes function.
- Added `time_to_expiry_years`, `impliedVolatility`, `openInterest`, `underlying_close`.
- Scaled features with `StandardScaler` and stored column order.

**Feature vector (8 inputs, Greeks first):**
`delta, gamma, theta, vega, time_to_expiry_years, impliedVolatility, openInterest, underlying_close`

## Data sources

Three sources, three different roles. Full term list: [`objective_approch/README.md` → Glossary](../../README.md#glossary). Derivation of IV/Greeks (workflow + formulas): [phase6](../phase6/phase6.md#workflow-how-the-derivation-runs).

| Source | Fetcher | Output | Role in this app |
|---|---|---|---|
| NSE F&O bhavcopy archive | `data/fetch_bhavcopy.py` | `data/nifty_options_real.parquet` (~817k rows, ~2y) | **Real training data.** Spans many days → sequences can be built. Carries only `date, expiry, strike, optionType, lastPrice, openInterest, underlying_close`; IV & Greeks are **derived** from `lastPrice` |
| Live NSE option chain | `data/fetch_market_data.py` (`nsepython`) | `data/nse_option_chain_snapshot.csv` (~1.1k rows, **one day**) | **Validation only.** NSE's live API returns only *today*; a single day cannot form sequences, so it never trains — it sanity-checks the Black-Scholes IV recovery against a real live feed |
| NIFTY index OHLCV | `data/fetch_market_data.py` (`yfinance`) | `data/nifty_hist_2y.csv`, `nifty_hist_5y.csv` | **Helper.** Backfills `underlying_close` for old-format bhavcopy days (the old archive omits it); 5y series feeds GARCH volatility in objective 2 |

## Files / evidence

| Artifact | Location |
|---|---|
| Greeks function | `src/utils.py::black_scholes_greeks`; notebook cell 10 (`bs_greeks`) |
| Feature list + scalers | `model/feature_columns.pkl`, `model/scalers.pkl` |
| Greeks validation | [`../tests/test_greeks.py`](../tests/test_greeks.py) (see [phase6](../phase6/phase6.md)) |
| Historical training fetcher | `data/fetch_bhavcopy.py` → `data/nifty_options_real.parquet` |
| Live data fetcher | `data/fetch_market_data.py` |
| Live NSE snapshot (validation) | `data/nse_option_chain_snapshot.csv` |

## Verification

[`../tests/test_colab_option_training.py`](../tests/test_colab_option_training.py) confirms
the notebook runs end-to-end and emits `feature_columns.pkl` with the 4 Greeks as features #1–4.
