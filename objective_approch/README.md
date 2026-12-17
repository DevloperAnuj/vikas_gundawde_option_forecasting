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

## Source of truth

- Plan: `plan.md`
- Objective wording: `Vikas-Gundawde-v2-Synopsys.pdf` (§6)
- Objective implementation summary: `objective_implementation_summary.md`
