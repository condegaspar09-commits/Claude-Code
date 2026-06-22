"""
CRITICAL TEST: Prove absence of look-ahead bias.

The test generates synthetic price data, runs the simulation over the full
period, then re-runs it with data truncated at a cut-off date, and asserts
that every decision (target weights / transactions) made before the cut-off
is IDENTICAL in both runs.

This is the walk-forward guarantee: on any date T, the strategy has the
same behaviour regardless of whether data after T exists in the dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.walkforward import SimulationConfig, run_simulation


def _make_synthetic_prices(
    tickers: list[str],
    start: str,
    end: str,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate log-normal daily price paths."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    data = {}
    for t in tickers:
        mu = rng.uniform(0.0001, 0.0008)
        sigma = rng.uniform(0.01, 0.025)
        log_rets = rng.normal(mu, sigma, len(dates))
        prices = 100 * np.exp(np.cumsum(log_rets))
        data[t] = prices
    return pd.DataFrame(data, index=dates)


TICKERS = ["AAA", "BBB", "CCC"]
SIM_START = "2022-01-03"
SIM_END = "2023-12-29"
CUTOFF = "2023-06-30"


@pytest.fixture(scope="module")
def synthetic_prices():
    return _make_synthetic_prices(TICKERS, "2021-07-01", SIM_END, seed=42)


@pytest.fixture(scope="module")
def config():
    from strategy.risk import BALANCED
    return SimulationConfig(
        tickers=TICKERS,
        start_date=SIM_START,
        end_date=SIM_END,
        initial_capital=100_000.0,
        rebalance_freq="W",
        benchmark_ticker="AAA",
        risk_profile=BALANCED,
        use_ml=False,
        random_seed=42,
    )


def test_no_lookahead_transactions(synthetic_prices, config):
    """
    Transactions made before CUTOFF must be identical whether or not
    future data (after CUTOFF) is present in the dataset.
    """
    # Run 1: full data
    result_full = run_simulation(synthetic_prices, config)

    # Run 2: data truncated at CUTOFF
    prices_truncated = synthetic_prices.loc[:CUTOFF].copy()
    config_truncated = SimulationConfig(
        tickers=config.tickers,
        start_date=config.start_date,
        end_date=CUTOFF,
        initial_capital=config.initial_capital,
        rebalance_freq=config.rebalance_freq,
        benchmark_ticker=config.benchmark_ticker,
        risk_profile=config.risk_profile,
        use_ml=config.use_ml,
        random_seed=config.random_seed,
    )
    result_truncated = run_simulation(prices_truncated, config_truncated)

    # Filter full-run transactions to those before/on CUTOFF
    cutoff_ts = pd.Timestamp(CUTOFF)
    txns_full_before = [
        t for t in result_full.transactions
        if pd.Timestamp(t.date) <= cutoff_ts
    ]
    txns_trunc = result_truncated.transactions

    assert len(txns_full_before) == len(txns_trunc), (
        f"Different number of transactions before cutoff: "
        f"full={len(txns_full_before)}, truncated={len(txns_trunc)}"
    )

    for i, (t_full, t_trunc) in enumerate(zip(txns_full_before, txns_trunc)):
        assert t_full.date == t_trunc.date, (
            f"Transaction {i}: date mismatch {t_full.date} vs {t_trunc.date}"
        )
        assert t_full.ticker == t_trunc.ticker, (
            f"Transaction {i}: ticker mismatch {t_full.ticker} vs {t_trunc.ticker}"
        )
        assert t_full.action == t_trunc.action, (
            f"Transaction {i}: action mismatch {t_full.action} vs {t_trunc.action}"
        )
        assert abs(t_full.shares - t_trunc.shares) < 1e-6, (
            f"Transaction {i}: shares mismatch {t_full.shares} vs {t_trunc.shares}"
        )


def test_no_lookahead_equity_curve(synthetic_prices, config):
    """
    Equity curve values up to CUTOFF must be identical in both runs.
    """
    result_full = run_simulation(synthetic_prices, config)

    prices_truncated = synthetic_prices.loc[:CUTOFF].copy()
    config_truncated = SimulationConfig(
        tickers=config.tickers,
        start_date=config.start_date,
        end_date=CUTOFF,
        initial_capital=config.initial_capital,
        rebalance_freq=config.rebalance_freq,
        benchmark_ticker=config.benchmark_ticker,
        risk_profile=config.risk_profile,
        use_ml=config.use_ml,
        random_seed=config.random_seed,
    )
    result_truncated = run_simulation(prices_truncated, config_truncated)

    cutoff_ts = pd.Timestamp(CUTOFF)
    eq_full_before = result_full.equity_curve.loc[:cutoff_ts]
    eq_trunc = result_truncated.equity_curve

    shared_idx = eq_full_before.index.intersection(eq_trunc.index)
    assert len(shared_idx) > 0, "No overlapping dates to compare"

    diff = (eq_full_before.loc[shared_idx] - eq_trunc.loc[shared_idx]).abs()
    max_diff = diff.max()

    assert max_diff < 0.01, (
        f"Equity curves diverge by {max_diff:.6f} before cut-off. "
        "This indicates look-ahead bias!"
    )


def test_window_never_exceeds_current_date(synthetic_prices, config):
    """
    Verify that the price window passed to strategy functions never
    includes dates beyond the current rebalancing date.
    This is enforced structurally by run_simulation slicing all_prices.loc[:date].
    We test it explicitly by patching the regime function.
    """
    import unittest.mock as mock
    from strategy import regime as regime_mod

    observed_max_dates: list[pd.Timestamp] = []
    original_fn = regime_mod.compute_all_regimes

    def spy_regimes(window_prices, *args, **kwargs):
        if not window_prices.empty:
            observed_max_dates.append(window_prices.index.max())
        return original_fn(window_prices, *args, **kwargs)

    with mock.patch.object(regime_mod, "compute_all_regimes", side_effect=spy_regimes):
        result = run_simulation(synthetic_prices.loc[:CUTOFF], config)

    rebalance_dates = result.rebalance_dates
    for i, (obs_max, reb_date) in enumerate(
        zip(observed_max_dates, rebalance_dates)
    ):
        assert obs_max <= reb_date, (
            f"Rebalance {i} on {reb_date.date()}: window max date {obs_max.date()} "
            "is in the future — LOOK-AHEAD DETECTED!"
        )
