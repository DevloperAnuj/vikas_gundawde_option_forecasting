# Objective 1 (a) — runnable checks

From the project root:

```bash
# notebook end-to-end: data -> Greeks -> six CE/PE x ITM/ATM/OTM models -> export
.venv/Scripts/python objective_approch/objective1/tests/test_colab_option_training.py

# Black-Scholes Greeks / IV derivation (settles gap #4)
.venv/Scripts/python objective_approch/objective1/tests/test_greeks.py
```

Both scripts locate the project root themselves, so they also run from inside this
folder (`python test_greeks.py`) or anywhere else.
