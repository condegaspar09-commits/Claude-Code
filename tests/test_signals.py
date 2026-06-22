"""Tests for signal computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy.signals import (
    combined_signal,
    compute_all_signals,
    compute_moving_average,
    momentum_signal,
    price_vs_ma_signal,
)


def _trending_up(n: int = 100) -> pd.Series:
    return pd.Series(np.linspace(100, 200, n))


def _trending_down(n: int = 100) -> pd.Series:
    return pd.Series(np.linspace(200, 100, n))


def _flat(n: int = 100) -> pd.Series:
    return pd.Series(np.ones(n) * 100.0)


class TestMovingAverage:
    def test_values(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        ma = compute_moving_average(s, 3)
        assert abs(ma.iloc[-1] - 4.0) < 1e-9

    def test_length_preserved(self):
        s = pd.Series(range(50))
        ma = compute_moving_average(s, 20)
        assert len(ma) == 50


class TestMomentumSignal:
    def test_positive_for_uptrend(self):
        assert momentum_signal(_trending_up(), 63) > 0

    def test_negative_for_downtrend(self):
        assert momentum_signal(_trending_down(), 63) < 0

    def test_zero_for_flat(self):
        s = _flat()
        assert abs(momentum_signal(s, 63)) < 1e-9

    def test_nan_for_short_series(self):
        assert np.isnan(momentum_signal(pd.Series([100.0]), 10))


class TestPriceVsMA:
    def test_positive_above_ma(self):
        s = _trending_up(100)
        # Last price is above moving average for upward trend
        assert price_vs_ma_signal(s, 50) > 0

    def test_negative_below_ma(self):
        s = _trending_down(100)
        assert price_vs_ma_signal(s, 50) < 0

    def test_nan_insufficient_data(self):
        s = pd.Series([100.0, 101.0])
        assert np.isnan(price_vs_ma_signal(s, 50))


class TestCombinedSignal:
    def test_uptrend_positive(self):
        assert combined_signal(_trending_up(), ma_window=20, momentum_lookback=30) > 0

    def test_downtrend_negative(self):
        assert combined_signal(_trending_down(), ma_window=20, momentum_lookback=30) < 0


class TestComputeAllSignals:
    def test_returns_series_with_correct_index(self):
        prices = pd.DataFrame({
            "A": _trending_up().values,
            "B": _trending_down().values,
        })
        signals = compute_all_signals(prices, ma_window=20, momentum_lookback=30)
        assert set(signals.index) == {"A", "B"}
        assert signals["A"] > signals["B"]
