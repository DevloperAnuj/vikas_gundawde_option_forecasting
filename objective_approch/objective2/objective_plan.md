# Objective 2 (b) — Plan

**Objective:** *Calculate change in implied volatility in the premium values of the strike price.*

Plan reference: [`plan.md`](../../plan.md) → Phase 6 (6A / 6B / 6C), renumbered below.

## Phases

| Phase | Focus | Plan ref | Status |
|-------|-------|----------|--------|
| [phase1](phase1/phase1.md) | GARCH volatility baseline | P6A | Planned |
| [phase2](phase2/phase2.md) | LSTM IV-change model | P6B | Planned |
| [phase3](phase3/phase3.md) | Integrated IV → premium pipeline | P6C | Planned |

## Order / dependencies

```
phase1 (GARCH baseline, 3y returns)
   └── phase2 (LSTM predicts IV change %, compare vs GARCH)
          └── phase3 (src/iv_forecast.py + dashboard Mode B)
                 └── feeds objective 1 & 3 premium model
```

## Deliverables

- `volatility_forecast_colab.ipynb`
- `model/iv_forecast_model.keras`, `model/iv_scaler.pkl`
- `src/iv_forecast.py`
