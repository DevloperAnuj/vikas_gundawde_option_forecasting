# Objective 4 (d) · Phase 3 — Metrics & reporting

> **Objective:** *"To compare the results with existing models by computing volatilities."*

| | |
|---|---|
| **Plan reference** | `plan.md` → Phase 8 |
| **Status** | Done |

## What we did

1. **Dashboard now shows real test metrics.** The sidebar *Model Performance
   (test set)* panel loads `model/test_metrics.json` and renders the **CNN-LSTM vs
   Linear-Regression** table per moneyness regime — no more placeholder text.
2. **Per-segment breakdown.** The table covers all six regimes
   (**CE/PE × ITM/ATM/OTM**), which is the requested per-segment comparison.
3. **Volatility comparison.** The same panel surfaces the objective-2 results
   (`garch_metrics.json`, `iv_perstrike_metrics.json`) — the deep IV-change model vs
   **random walk / ridge / GARCH**.
4. **Black-Scholes deviation** remains live in the prediction box (phase 2).

## Per-segment test metrics

| Regime | CNN R² | LR R² | CNN MSE | LR MSE | MAE (₹) | MAPE |
|---|---|---|---|---|---|---|
| CE_ITM | 0.986 | 0.982 | 21,608 | 28,754 | 70.4 | 34.9% |
| CE_ATM | **0.997** | 0.993 | 12,409 | 27,174 | 66.3 | 28.8% |
| CE_OTM | 0.993 | 0.985 | 17,037 | 35,811 | 51.2 | 157.5% |
| PE_ITM | 0.948 | 0.839 | 35,740 | 110,895 | 76.7 | 222.6% |
| PE_ATM | 0.985 | 0.972 | 14,063 | 26,447 | 59.4 | 47.9% |
| PE_OTM | 0.969 | 0.881 | 6,086 | 23,661 | 33.2 | 119.8% |

**The CNN-LSTM beats Linear Regression on all six regimes** — MSE is **25–74% lower**
(largest gains on puts: PE_ITM −68%, PE_OTM −74%).

## Volatility-model comparison ("by computing volatilities")

| Comparison | Result |
|---|---|
| Daily ATM IV change | random walk MAE **0.68pp** beats GARCH (1.95pp); GARCH direction 56% |
| GARCH vs IV level | `corr(ATM IV, GARCH annualised vol) = 0.71` |
| Per-strike IV change | **deep MLP R² 0.210, RMSE 6.55 vs random walk 7.37 (−11%)**, direction 56% |
| Per-strike vs linear | deep MLP also beats ridge (R² 0.185) |
| End-to-end | IV forecast improves premium **MAPE 142% → 136%** |

Full write-ups: objective 2 [phase1](../objective2/phase1/phase1.md),
[phase2b](../objective2/phase2b/phase2b.md), [phase3](../objective2/phase3/phase3.md).

## Files / evidence

| Artifact | Location |
|---|---|
| Per-regime metrics | `model/test_metrics.json` |
| Volatility metrics | `model/garch_metrics.json`, `model/iv_perstrike_metrics.json` |
| End-to-end verification | `model/iv_premium_verification.json` |
| Dashboard reporting | `app.py` (Model Performance panel) |

## Verification

`app.py` boots headless and renders the per-regime table and volatility comparison
from the JSON artifacts (no placeholders).
