"""Tests for performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metrics.performance import (
    cagr,
    compute_all_metrics,
    daily_returns,
    drawdown_series,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    total_return,
    win_rate,
)


def _make_equity(returns: list[float], start: float = 100.0) -> pd.Series:
    dates = pd.date_range("2020-01-02", periods=len(returns) + 1, freq="B")
    values = [start]
    for r in returns:
        values.append(values[-1] * (1 + r))
    return pd.Series(values, index=dates)


class TestTotalReturn:
    def test_positive(self):
        eq = _make_equity([0.01] * 100)
        assert total_return(eq) > 0

    def test_exact(self):
        eq = pd.Series([100.0, 150.0], index=pd.date_range("2020-01-01", periods=2))
        assert abs(total_return(eq) - 0.5) < 1e-9

    def test_empty(self):
        import math
        assert math.isnan(total_return(pd.Series(dtype=float)))


class TestCAGR:
    def test_positive_for_growth(self):
        eq = _make_equity([0.001] * 252)  # ~1 year
        assert cagr(eq) > 0

    def test_approximately_correct(self):
        # 10% daily for 1 year ≈ very high CAGR
        # Test a gentle uptrend instead
        eq = pd.Series(
            [100.0 * (1.10 ** (i / 365)) for i in range(366)],
            index=pd.date_range("2020-01-01", periods=366),
        )
        assert abs(cagr(eq) - 0.10) < 0.01


class TestSharpe:
    def test_positive_for_positive_mean(self):
        rng = np.random.default_rng(0)
        # Mean positive return with realistic noise → positive Sharpe
        returns = list(rng.normal(0.001, 0.01, 252))
        eq = _make_equity(returns)
        assert sharpe_ratio(eq) > 0

    def test_negative_for_negative_mean(self):
        rng = np.random.default_rng(1)
        returns = list(rng.normal(-0.001, 0.01, 252))
        eq = _make_equity(returns)
        assert sharpe_ratio(eq) < 0


class TestMaxDrawdown:
    def test_no_drawdown(self):
        eq = _make_equity([0.01] * 20)
        assert abs(max_drawdown(eq)) < 1e-6

    def test_known_drawdown(self):
        # Peak at 200, trough at 100 → -50% drawdown
        eq = pd.Series(
            [100, 150, 200, 150, 100, 120],
            index=pd.date_range("2020-01-01", periods=6),
        )
        assert abs(max_drawdown(eq) - (-0.5)) < 1e-9


class TestWinRate:
    def test_all_positive(self):
        eq = _make_equity([0.01] * 50)
        assert abs(win_rate(eq) - 1.0) < 1e-9

    def test_half(self):
        returns = [0.01, -0.01] * 50
        eq = _make_equity(returns)
        assert abs(win_rate(eq) - 0.5) < 0.05


class TestComputeAllMetrics:
    def test_returns_all_keys(self):
        eq = _make_equity([0.001] * 252)
        metrics = compute_all_metrics(eq, [])
        expected = {
            "total_return", "cagr", "annualised_vol",
            "sharpe", "sortino", "max_drawdown",
            "win_rate", "num_transactions",
        }
        assert set(metrics.keys()) == expected
