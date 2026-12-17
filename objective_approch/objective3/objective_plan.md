# Objective 3 (c) — Plan

**Objective:** *CNN-LSTM to approximate change in option price.*

Plan reference: [`plan.md`](../../plan.md) (Phases 1, 2, 4), renumbered below.

## Phases

| Phase | Focus | Plan ref | Status |
|-------|-------|----------|--------|
| [phase1](phase1/phase1.md) | Sequence dataset (10-step windows) | P1.11 | Done |
| [phase2](phase2/phase2.md) | CNN-LSTM architecture, training & export | P2 | Done |
| [phase3](phase3/phase3.md) | Inference engine | P4.2 | Done |

## Order / dependencies

```
phase1 (fixed-expiry sequences per strike/expiry)
   └── phase2 (Conv1D -> LSTM -> Dense, train, export)
          └── phase3 (single-snapshot inference, SEQ_LEN=10)
```

## Notes

- Six per-regime models are shipped (`CE`+`PE` × `ITM`/`ATM`/`OTM`), satisfying
  synopsis §7. The CNN-LSTM architecture is identical for all six; only the
  scaler + weights specialise each regime.
- Full training run happens on Colab T4 GPU.
