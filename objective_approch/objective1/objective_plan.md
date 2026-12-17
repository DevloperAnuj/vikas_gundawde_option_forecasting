# Objective 1 (a) — Plan

**Objective:** *Greeks as input to find approximate time value in the option premium.*

Plan reference: [`plan.md`](../../plan.md) (Phases 1, 2, 4, 5) — renumbered below
for this objective.

## Phases

| Phase | Focus | Plan ref | Status |
|-------|-------|----------|--------|
| [phase1](phase1/phase1.md) | Data pipeline & Greeks as inputs | P1 | Done |
| [phase2](phase2/phase2.md) | Time-value target & retrain | P2 | Done |
| [phase3](phase3/phase3.md) | Local inference engine | P4 | Done |
| [phase4](phase4/phase4.md) | Dashboard: Greeks & time-value display | P5 | Done |
| [phase5](phase5/phase5.md) | Separate CE/PE × ITM/ATM/OTM models (§7 coverage) | P2.7-B | Done* |

\* Code and local verification complete; the Colab retrain that ships the six
artifacts to `model/` is still pending.

## Order / dependencies

```
phase1 (data + Greeks)
   └── phase2 (target = time_value, train & export)
          ├── phase3 (load model, single-point inference)
          ├── phase4 (dashboard shows Greeks -> time value)
          └── phase5 (six CE/PE × ITM/ATM/OTM regime models, §7)
```

## Open items

- **Greeks source:** computed via Black-Scholes; NSE exposes neither Greeks nor IV
  (IV recovered by inversion).
- **Retrain:** six regime models are built and locally verified; the Colab run that
  ships the six artifacts to `model/` is still pending.
- **Model quality:** ITM/OTM regimes are data-rich; ATM regimes are thinner (ATM time
  value is the most non-linear) — watch per-regime R² in `test_metrics.json`.
