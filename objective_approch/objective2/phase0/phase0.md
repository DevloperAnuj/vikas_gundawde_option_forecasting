# Objective 2 (b) · Phase 0 — Scope & data reality

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6 |
| **Status** | Scoping complete — ready to implement |

## What "change in implied volatility" needs

IV must be a **predicted output**, not just an input feature:

```
target = IV_(t+1) − IV_t          (change in implied volatility, % points)
```

That requires a **daily IV time series** — which the current pipeline does not
build. This phase fixes the data definition before any model is trained.

## Data reality (measured on `data/nifty_options_real.parquet`)

| Fact | Value |
|---|---|
| Rows / trading days / contracts | 817,667 / **494** (2024-12-17 → 2026-12-17) / 25,035 |
| **IV column** | ❌ **absent** — NSE bhavcopy has only price, OI, underlying |
| Consecutive-day transitions per contract | **590,131** → per-strike IV change is abundant |
| `data/nifty_hist_2y.csv` | 494 daily Nifty returns, same dates → GARCH input |
| `data/nifty_hist_5y.csv` | **1,233** daily Nifty returns (2021-12-20 → 2026-12-16) — longer GARCH fit |

> ⚠️ The original plan assumed an options chain *with* an `impliedVolatility`
> column. It does not exist. **IV must be derived by inverting Black-Scholes**
> on the traded close (exactly as objective 1 does) — this is settled and
> validated in [objective1/phase6](../objective1/phase6/phase6.md).

### IV series behaviour (measured)

| Series | IV level (mean ± std) | IV-change std | corr(level, change) |
|---|---|---|---|
| Nearest-expiry ATM (CE / PE) | 13.81 / 13.62 ± ~5.4 | 4.42 / 4.46 pp | +0.42 / +0.40 |
| Constant-maturity 15–45d ATM (CE / PE) | 13.54 / 13.25 ± ~4.1 | 3.18 / 2.09 pp | +0.36 / +0.27 |
| **30d-interpolated ATM (CE/PE mean)** | **14.0 ± 3.3** | **2.47 pp** | +0.37 |
| **+ CE/PE agreement filter (adopted)** | **13.5 ± 2.9** | **1.11 pp** | +0.19 |

The nearest-expiry series is inflated by **weekly expiry-rollover jumps**;
term-structure interpolation to a fixed 30-day tenor is cleaner still (2.47pp).
It is *also* distorted by a second artifact — on ~24% of days the CE and PE legs of
the **same** contract diverge sharply (e.g. `iv_ce` 46% vs `iv_pe` 7%, a stale
price on one leg), and their *mean* then jumps ±10pp. Requiring the two legs to agree
(`|iv_ce − iv_pe| ≤ 3pp`, 119/494 days bridged by interpolation) gives the realistic
**1.11pp** change std. → **this is the primary series** (`data/iv_series_atm.csv`,
implemented in phase 1).

## Why constant-maturity ATM is primary (and per-strike is secondary)

Implied volatility is not a single number — it is a **surface** over
`(strike × expiry × time)`. "The change in IV" is therefore well-defined only once
we fix *which point of the surface* we track. Two choices are defensible:

**Primary — daily constant-maturity (~30d) ATM IV change**

- **Comparable across time.** A fixed 30-day, at-the-money point is the market's
  headline volatility (essentially what India VIX / CBOE VIX measure), so `IV_t` on
  one day means the same thing as on another.
- **Free of contract-lifecycle noise.** A *specific* contract's IV whipsaws as it
  approaches expiry (gamma → ∞) and is stale for illiquid strikes. On this data the
  nearest-expiry series has a **4.4pp** daily change std; interpolating to a 30-day
  tenor cuts it to **2.5pp**.
- **Matches the baseline.** GARCH forecasts exactly one variance per day, so the
  GARCH-vs-LSTM comparison is apples-to-apples only at the market/ATM level.
- **Learnable target.** One clean, near-stationary series per day — the right shape
  for a sequence model.

**Secondary — per-strike `diff(IV)` within `(strike, expiry, type)`**

- **Literal synopsis wording** — *"change in implied volatility in the premium
  values of the strike price"*.
- **Data-rich** — 590,131 consecutive transitions vs 494 daily points — so it can
  train a higher-capacity model and is a strong robustness check.
- **Preserves the smile/skew** that the ATM series intentionally discards.

**Why keep both.** The constant-maturity series gives a clean, defensible headline
number and a fair GARCH comparison; the per-strike dataset proves the same pipeline
works at the strike level the synopsis names. The headline model and metrics use the
primary series; the per-strike model is reported alongside as the strike-level result.

## Scope decisions

| # | Decision |
|---|---|
| **D1** | **Two targets.** Primary: daily **constant-maturity (~30d) ATM IV change** for the LSTM/GARCH. Secondary: per-strike `diff(IV)` within `(strike, expiry, type)` — the literal "premium values of the strike price" wording. Implemented in [phase2b](phase2b/phase2b.md) with an `OI > 0` liquidity filter. |
| **D2** | **Data:** reuse the real parquet; IV by inversion. GARCH fit on **5 years** of Nifty returns (`data/nifty_hist_5y.csv`, 1,233 rows, committed offline — more data → better GARCH estimates); both models evaluated on the shared **2y IV window** (494 days). |
| **D3** | **Features** (window ≥20d): log return, daily range, `|return|`, 5d/21d realized vol, current IV, OI change, put-call ratio. |
| **D4** | **Baseline:** GARCH(1,1) via the `arch` package (new dependency). |
| **D5** | **Model:** `LSTM(64) → LSTM(32) → Dense(16,ReLU) → Dense(1)` per `docs/objective_b_implementation.md`. |
| **D6** | **Evaluation:** MAE/RMSE of IV change + **direction hit-rate**, then downstream **premium MAPE with vs without** the IV forecast (the objective's real payoff). |
| **D7** | **Artifacts:** `volatility_forecast_colab.ipynb`, `model/iv_forecast_model.keras`, `model/iv_scaler.pkl`, `src/iv_forecast.py`, `objective_approch/objective2/tests/test_colab_volatility.py`. |

## Confirmations

1. ✅ **Primary target = daily constant-maturity ATM IV series**, with per-strike
   change as the secondary target (confirmed).
2. ✅ **History:** GARCH fit on 5y Nifty returns (`data/nifty_hist_5y.csv`); both
   models evaluated on the shared 2-year IV window (494 days).

## Evidence

Recon run locally on the real parquet (`py_vollib` IV inversion):

```
CE ATM nearest-expiry  IV mean 13.81  change std 4.421  corr +0.421   (n=493)
PE ATM nearest-expiry  IV mean 13.62  change std 4.459  corr +0.396   (n=494)
CE 15-45d ATM          IV mean 13.54  change std 3.177  corr +0.357   (n=494)
PE 15-45d ATM          IV mean 13.25  change std 2.085  corr +0.273   (n=494)
```
