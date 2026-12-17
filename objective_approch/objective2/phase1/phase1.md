# Objective 2 (b) · Phase 1 — GARCH volatility baseline

> **Objective:** *"To apply deep learning approach to calculate change in implied volatility in the premium values of the strike price."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 6A |
| **Status** | Done |

## What we did

1. Built the daily **constant-maturity (~30-day) ATM implied-volatility series**:
   invert Black-Scholes on the traded close → **term-structure interpolate** to a
   fixed 30-day tenor → **CE/PE agreement filter** (bridge days where the two legs of
   one contract disagree by more than 3pp, i.e. one stale leg — 119/494 days).
   The agreement filter alone cuts the change std from 2.47pp to **1.11pp** (a single
   stale leg was creating ±10pp phantom jumps). → `data/iv_series_atm.csv` (494 days).
2. Fitted **GARCH(1,1)** on 5 years of Nifty returns (738 training returns strictly
   before the IV window).
3. Generated **1-step-ahead out-of-sample** conditional volatility from the fitted
   parameters via the GARCH recursion (`σ²ₜ₊₁ = ω + α·εₜ² + β·σ²ₜ`), verified to
   match `arch`'s own forecast.
4. Scored the IV-change baselines against the realised `IVₜ₊₁ − IVₜ`.

## Results

**GARCH(1,1) fit** (5y Nifty returns):

| μ | ω | α | β | persistence (α+β) |
|---|---|---|---|---|
| 0.0943 | 0.0655 | 0.1679 | 0.7552 | **0.9231** |

**Out-of-sample evaluation** — 494 days (2024-12-17 → 2026-12-17), IV level mean 13.49%:

| Baseline | MAE (pp) | RMSE (pp) | Direction hit |
|---|---|---|---|
| Random walk (`Δ = 0`) | **0.676** | **1.054** | — (no sign call) |
| GARCH raw (`σ̂ₜ − IVₜ₋₁`) | 1.950 | 2.689 | 0.560 |
| GARCH calibrated (+0.10pp offset) | 1.943 | 2.687 | 0.554 |

Volatility **level**: `corr(ATM IV, GARCH annualised vol) = 0.706`; GARCH vs 21-day
realised vol RMSE = 3.19 / MAE = 2.49.

## Findings

- Daily ATM IV change is **close to a random walk** — the naive `Δ = 0` baseline has
  the lowest magnitude error (MAE 0.68pp). This is the number phase 2 must beat.
- GARCH has **no magnitude edge** on IV change (its conditional vol and IV differ in
  level and dynamics), but a **modest directional edge** (~56%).
- GARCH conditional vol tracks the IV **level** reasonably (r = 0.71) — better than
  its *change* tracking, since IV carries a variance risk premium.

## Files / evidence

| Artifact | Location |
|---|---|
| Notebook (phase 1 cells) | `volatility_forecast_colab.ipynb` |
| IV series | `data/iv_series_atm.csv` |
| Baseline metrics | `model/garch_metrics.json` |
| IV vs GARCH vs realised vol | `model/volatility_history.png` |
| Local pre-Colab harness | [`../tests/test_colab_volatility.py`](../tests/test_colab_volatility.py) |

## Verification

`.venv/Scripts/python test_colab_volatility.py` → **PASSED** (real parquet + 5y CSV,
IV inversion + agreement filter + GARCH fit + forecasting all executed locally).
