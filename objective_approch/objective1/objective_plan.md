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

## Order / dependencies

```
phase1 (data + Greeks)
   └── phase2 (target = time_value, train & export)
          └── phase3 (load model, single-point inference)
                 └── phase4 (dashboard shows Greeks -> time value)
```

## Open items

- **Coverage:** CE + near-ATM only; PE and full ITM/ATM/OTM handling still to do
  (synopsis §7).
- **Greeks source:** computed via Black-Scholes; NSE exposes neither Greeks nor IV
  (IV recovered by inversion).
- **Model quality:** retrained on the real 2-year bhavcopy dataset — validation now
  tracks training (no overfitting), early stop ~epoch 31 (see `model/README.md`).
