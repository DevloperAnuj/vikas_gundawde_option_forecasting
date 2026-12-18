# Objective Approach — Deep Learning for Option Premium Forecasting

Map of the synopsis objectives to the phases planned/built to achieve each one.
Objectives are taken verbatim from the synopsis (§6, "Objectives of Study").

## Objectives (from `Vikas-Gundawde-v2-Synopsys.pdf`)

| # | Objective |
|---|-----------|
| 1 (a) | Apply deep learning using option **Greeks as input to find approximate time value** in the option premium. |
| 2 (b) | Apply deep learning to **calculate change in implied volatility** in the premium values of the strike price. |
| 3 (c) | Apply **CNN-LSTM to approximate change in option price**. |
| 4 (d) | **Compare results with existing models** by computing volatilities. |

## Structure

```
objective_approch/
├── objective1/            # (a) Greeks -> time value
│   ├── objective.md         # what the objective is
│   ├── objective_plan.md    # phase plan for this objective
│   ├── phase1/phase1.md
│   ├── phase2/phase2.md
│   └── ...
├── objective2/            # (b) change in implied volatility
├── objective3/            # (c) CNN-LSTM option price
└── objective4/            # (d) comparison with existing models
```

## Progress

| Objective | Phases | Done | Partial | Planned |
|-----------|:------:|:----:|:-------:|:-------:|
| 1 (a) Greeks → time value | 6 | 6 | – | – |
| 2 (b) IV change          | 5 | 5 | – | – |
| 3 (c) CNN-LSTM price     | 3 | 3 | – | – |
| 4 (d) comparison         | 3 | 3 | – | – |

**Status legend:** `Done` · `Partial` · `Planned`

## Runnable checks

Every objective keeps its checks in `<objective>/tests/` — run from the project root:

| Objective | Command |
|-----------|---------|
| 1 (a) | `.venv/Scripts/python objective_approch/objective1/tests/test_colab_option_training.py` |
| 1 (a) | `.venv/Scripts/python objective_approch/objective1/tests/test_greeks.py` |
| 2 (b) | `.venv/Scripts/python objective_approch/objective2/tests/test_colab_volatility.py` |
| 2 (b) | `.venv/Scripts/python objective_approch/objective2/tests/test_iv_forecast.py` |

## Glossary

Plain-language reference for readers new to options / ML. For how IV and the
Greeks are actually derived (workflow + formulas), see
[`phase6`](objective1/phase6/phase6.md#math--symbols); for how each data source is
used see [`phase1`](objective1/phase1/phase1.md#data-sources).

**Market & data**

| Term | Full form | Meaning |
|---|---|---|
| NSE | National Stock Exchange | India's main stock exchange (data source) |
| NIFTY 50 | NIFTY 50 index | Basket of India's top 50 companies; options are traded on this index |
| F&O | Futures & Options | NSE's derivatives segment |
| OHLCV | Open, High, Low, Close, Volume | The five values recorded per trading day |
| EOD | End Of Day | Final price of the day |
| bhavcopy | *bhav* = "price/rate" (Marathi) + copy | NSE's official daily price file: EOD price & open interest per contract |
| OI | Open Interest | Option contracts still open (not yet closed) |
| yfinance | Yahoo Finance library | Free source of NIFTY index daily history |

**Options**

| Term | Full form | Meaning |
|---|---|---|
| CE | Call European | A call option (bet price goes **up**) |
| PE | Put European | A put option (bet price goes **down**) |
| S | Spot / underlying price | Current index value |
| K | Strike (strike price) | Price the option is set against |
| T | Time to expiry | Years remaining until the option expires |
| r | Risk-free rate | Safe-return rate used in pricing math (we use 6.5%/yr) |
| ITM | In The Money | Option already profitable if exercised |
| ATM | At The Money | Strike ≈ current price (`S ≈ K`) |
| OTM | Out The Money | Option currently worthless if exercised |
| IV | Implied Volatility | Market's expected future price swings, back-solved from price |
| BS | Black-Scholes | Standard formula for European option pricing / Greeks |
| Greeks | Delta (Δ), Gamma (Γ), Theta (Θ), Vega (ν) | Price sensitivities: to price, to price-change, to time, to volatility |
| Intrinsic value | — | Profit if exercised now: `max(S−K,0)` CE / `max(K−S,0)` PE |
| Time value | — | Premium left above intrinsic; **the quantity this project predicts** |

**Model / ML**

| Term | Full form | Meaning |
|---|---|---|
| CNN-LSTM | Convolutional Neural Network + Long Short-Term Memory | The deep-learning model (CNN finds patterns, LSTM remembers sequences) |
| LR | Linear Regression | Simple baseline model we must beat |
| R² | R-squared | 0–1, share of variation explained (1 = perfect) |
| MAE / MSE / MAPE | Mean Absolute Error / Mean Squared Error / Mean Absolute Percentage Error | Error in ₹ / ₹² / % |
| StandardScaler | — | Rescales inputs to a common range for stable training |
| regime | — | A model slice, e.g. `CE_ITM`, `PE_ATM` (type × moneyness) |
| seq_len | sequence length | Time steps fed to the LSTM (we use 10) |

## Data sources (which file does what)

| Source | Fetcher | Output | Role |
|---|---|---|---|
| NSE F&O bhavcopy archive | `data/fetch_bhavcopy.py` | `data/nifty_options_real.parquet` (~817k rows, ~2y) | **Real training data** — spans many days, so sequences can be built. No IV/Greeks in the file; both are derived from `lastPrice` via Black-Scholes |
| Live NSE option chain | `data/fetch_market_data.py` (`nsepython`) | `data/nse_option_chain_snapshot.csv` (~1.1k rows, **one day**) | **Validation only** — a live-feed sanity check for the Black-Scholes IV recovery. A single day cannot form sequences, so it never trains |
| NIFTY index OHLCV | `data/fetch_market_data.py` (`yfinance`) | `data/nifty_hist_2y.csv`, `nifty_hist_5y.csv` | Helper — backfills `underlying_close` for old-format bhavcopy days, and feeds GARCH volatility (objective 2) |

## Source of truth

- Plan: `plan.md`
- Objective wording: `Vikas-Gundawde-v2-Synopsys.pdf` (§6)
- Objective implementation summary: `objective_implementation_summary.md`
