# Objective 4 (d) — Plan

**Objective:** *Compare the results with existing models by computing volatilities.*

Plan reference: [`plan.md`](../../plan.md) (Phases 2, 5, 8), renumbered below.

## Phases

| Phase | Focus | Plan ref | Status |
|-------|-------|----------|--------|
| [phase1](phase1/phase1.md) | Linear regression baseline | P2.8 | Done |
| [phase2](phase2/phase2.md) | Black-Scholes comparison | P2.9 / P5.5 | Done |
| [phase3](phase3/phase3.md) | Metrics & reporting | P8 | Partial |

## Order / dependencies

```
phase1 (LinearRegression baseline, side-by-side metrics)
   └── phase2 (Black-Scholes reference + payoff + reasoning)
          └── phase3 (test_metrics.json -> dashboard, per-segment breakdown)
```

## Open items

- Save/load `model/test_metrics.json` (dashboard still shows placeholder text).
- Per-segment metrics: CE vs PE, ITM vs ATM vs OTM, time-to-expiry buckets.
- Volatility-based comparison (depends on objective 2's GARCH / IV model).
