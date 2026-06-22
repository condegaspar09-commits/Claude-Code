# Walk-Forward Investment Strategy Simulator

A backtesting application that simulates an adaptive investment strategy using a **rolling 6-month walk-forward window** — the strategy never accesses future data.

> ⚠️ Educational tool only. Backtest results do not guarantee future performance.

---

## Features

- **Strict no-look-ahead**: at each rebalancing date T, the strategy can only observe data in `[T − 6 months, T]`. Verified by automated tests.
- **Walk-forward parameter optimisation**: at each step, selects MA/momentum parameters that performed best in the *preceding* 6-month window (small grid to limit overfitting).
- **Regime detection**: classifies each asset and the overall market as favourable/unfavourable based on trend and volatility.
- **Volatility targeting**: positions sized inversely proportional to recent volatility, scaled to a target portfolio volatility.
- **Three risk profiles**: conservador, equilibrado, agressivo — control vol target, position caps, stop-loss, and drawdown circuit-breaker.
- **Transaction costs**: configurable commission and slippage per trade.
- **ML overlay (optional)**: logistic regression trained on the 6-month window predicts next-period direction and scales weights.
- **Benchmarks**: buy-and-hold SPY and equal-weight universe.
- **Metrics**: CAGR, Sharpe, Sortino, max drawdown, win rate, number of transactions.

---

## Installation

```bash
pip install -r requirements.txt
```

Python 3.11+ required.

---

## Running the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Running tests

```bash
pytest tests/ -v
```

The most important test is `tests/test_no_lookahead.py`, which proves absence of look-ahead bias by running the simulation twice (full data vs. truncated data) and asserting identical decisions before the cut-off date.

---

## Project structure

```
├── app.py                    # Streamlit UI
├── requirements.txt
├── data/
│   ├── loader.py             # yfinance download + parquet cache
│   └── universe.py           # default tickers and constants
├── strategy/
│   ├── signals.py            # momentum / trend signals
│   ├── regime.py             # bull/bear regime detection
│   ├── sizing.py             # volatility-targeted position sizing
│   ├── risk.py               # risk profiles, stop-loss, circuit-breaker
│   └── optimizer.py          # walk-forward parameter grid search
├── engine/
│   ├── portfolio.py          # portfolio state (cash, shares, P&L)
│   ├── execution.py          # trade execution with costs
│   └── walkforward.py        # core walk-forward simulation loop
├── metrics/
│   └── performance.py        # CAGR, Sharpe, Sortino, drawdown…
└── tests/
    ├── test_no_lookahead.py  # CRITICAL: proves no look-ahead
    ├── test_signals.py
    ├── test_engine.py
    └── test_metrics.py
```

---

## Walk-forward invariant

The core invariant enforced by `engine/walkforward.py`:

```python
# At rebalancing date T, only slice up to and including T:
window_prices = all_prices.loc[window_start:date, tickers].copy()
# `date` is the current rebalancing date — future rows are never selected.
```

This is tested in `tests/test_no_lookahead.py`:

1. Run simulation with full dataset → record all transactions.
2. Re-run with dataset truncated at an arbitrary cut-off date.
3. Assert transactions before the cut-off are byte-for-byte identical.

---

## Data caching

Downloaded price data is cached as Parquet files under `.cache/`. Delete this directory to force a fresh download.

---

## Reproducibility

All random operations use `random_seed=42` by default (configurable). Results are reproducible for a given dataset and parameter set.
