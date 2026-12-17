# Objective 2 (b) · Phase 1 — GARCH volatility baseline

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6A |
| **Status** | Done |

## What we did

1. Built the daily **constant-maturity (~30-day) ATM implied-volatility series** by
   inverting Black-Scholes on the traded close, then **term-structure interpolating**
   to a fixed 30-day tenor (removes listed-expiry jumps — see
   [phase0](../phase0/phase0.md)). → `data/iv_series_atm.csv` (494 days).
2. Fitted **GARCH(1,1)** on 5 years of Nifty returns (738 training returns strictly
   before the IV window).
3. Generated **1-step-ahead out-of-sample** conditional volatility from the fitted
   parameters via the GARCH recursion (`σ²ₜ₊₁ = ω + α·εₜ² + β·σ²ₜ`), verified to
   match `arch`'s own forecast.
4. Scored three IV-change baselines against the realised `IVₜ₊₁ − IVₜ`.

## Results

**GARCH(1,1) fit** (5y Nifty returns):

| μ | ω | α | β | persistence (α+β) |
|---|---|---|---|---|
| 0.0943 | 0.0655 | 0.1679 | 0.7552 | **0.9231** |

**Out-of-sample evaluation** — 494 days (2024-12-17 → 2026-12-17):

| Baseline | MAE (pp) | RMSE (pp) | Direction hit |
|---|---|---|---|
| Random walk (`Δ = 0`) | **1.529** | **2.466** | — (no sign call) |
| GARCH raw (`σ̂ₜ − IVₜ₋₁`) | 2.330 | 3.179 | **0.600** |
| GARCH calibrated (+0.62pp offset) | 2.280 | 3.119 | **0.609** |

Volatility **level**: `corr(ATM IV, GARCH annualised vol) = 0.617`; GARCH vs 21-day
realised vol RMSE = 3.19 / MAE = 2.49.

## Findings

- Daily ATM IV change is **close to a random walk** — the naive `Δ = 0` baseline has
  the lowest magnitude error (MAE 1.53pp). This is the number phase 2 must beat.
- GARCH has **no magnitude edge but a real directional one**: it gets the sign of the
  IV change right **60–61%** of the time.
- GARCH conditional vol tracks the IV **level** only moderately (r = 0.62) — expected,
  since IV carries a variance risk premium that realised-vol models do not capture.

## Files / evidence

| Artifact | Location |
|---|---|
| Notebook (phase 1 cells) | `volatility_forecast_colab.ipynb` |
| IV series | `data/iv_series_atm.csv` |
| Baseline metrics | `model/garch_metrics.json` |
| IV vs GARCH vs realised vol | `model/volatility_history.png` |
| Local pre-Colab harness | `test_colab_volatility.py` |

## Verification

`.venv/Scripts/python test_colab_volatility.py` → **PASSED** (real parquet + 5y CSV,
IV inversion + GARCH fit + forecasting all executed locally).
