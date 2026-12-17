# Objective 1 (a) · Phase 1 — Data pipeline & Greeks as inputs

> **Objective:** *"To apply deep learning approach using option greeks as input to find approximate time value in the option premium."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 1 |
| **Status** | Done |

## What we did

- Fetched Nifty50 OHLCV via `yfinance` (`^NSEI`) — 494 daily rows / 2 years → `data/nifty_hist_2y.csv`.
- Fetched the live NSE NIFTY option chain via `nsepython` — 1,087 real rows (CE + PE) with price and open interest; IV is recovered by **inverting Black-Scholes** because the NSE feed does not expose IV → `data/nse_option_chain_snapshot.csv`.
- Built the historical training set with the notebook's synthetic generator (Black-Scholes + IV smile over 2 years, **fixed weekly Thursday expiries**).
- Computed Greeks — Delta, Gamma, Theta, Vega — from (S, K, T, r, IV) with a shared Black-Scholes function.
- Added `time_to_expiry_years`, `impliedVolatility`, `openInterest`, `underlying_close`.
- Scaled features with `StandardScaler` and stored column order.

**Feature vector (8 inputs, Greeks first):**
`delta, gamma, theta, vega, time_to_expiry_years, impliedVolatility, openInterest, underlying_close`

## Files / evidence

| Artifact | Location |
|---|---|
| Greeks function | `src/utils.py::black_scholes_greeks`; notebook cell 10 (`bs_greeks`) |
| Feature list + scalers | `model/feature_columns.pkl`, `model/scalers.pkl` |
| Greeks validation | [`../tests/test_greeks.py`](../tests/test_greeks.py) (see [phase6](../phase6/phase6.md)) |
| Real data fetcher | `data/fetch_market_data.py` |
| Live NSE snapshot | `data/nse_option_chain_snapshot.csv` |

## Verification

[`../tests/test_colab_option_training.py`](../tests/test_colab_option_training.py) confirms
the notebook runs end-to-end and emits `feature_columns.pkl` with the 4 Greeks as features #1–4.
