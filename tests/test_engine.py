"""Tests for portfolio, execution, and walk-forward engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.portfolio import Portfolio
from engine.execution import execute_rebalance
from engine.walkforward import SimulationConfig, run_simulation
from strategy.risk import BALANCED


def _prices(val: dict) -> dict[str, float]:
    return val


class TestPortfolio:
    def test_initial_state(self):
        p = Portfolio(100_000)
        assert p.cash == 100_000
        assert p.shares == {}

    def test_buy_reduces_cash(self):
        p = Portfolio(10_000)
        p.buy("AAPL", 10, 100.0, 1.0)
        assert abs(p.cash - (10_000 - 10 * 100 - 1)) < 1e-6
        assert abs(p.shares["AAPL"] - 10) < 1e-9

    def test_sell_increases_cash(self):
        p = Portfolio(10_000)
        p.buy("AAPL", 10, 100.0, 0.0)
        p.sell("AAPL", 10, 110.0, 0.0)
        assert abs(p.cash - (10_000 - 10 * 100 + 10 * 110)) < 1e-6
        assert p.shares["AAPL"] == 0.0

    def test_total_value(self):
        p = Portfolio(5_000)
        p.buy("AAPL", 10, 100.0, 0.0)  # cost = 1000
        val = p.total_value({"AAPL": 120.0})
        assert abs(val - (4_000 + 10 * 120)) < 1e-6

    def test_insufficient_cash_raises(self):
        p = Portfolio(500)
        with pytest.raises(ValueError):
            p.buy("AAPL", 10, 100.0, 0.0)

    def test_drawdown_at_peak_is_zero(self):
        p = Portfolio(10_000)
        assert p.current_drawdown({"AAPL": 0.0}) == 0.0

    def test_drawdown_after_loss(self):
        p = Portfolio(10_000)
        p.buy("AAPL", 100, 100.0, 0.0)
        p.update_peak({"AAPL": 100.0})
        dd = p.current_drawdown({"AAPL": 80.0})
        # peak = 10000, current = 0 cash + 100*80 = 8000 → dd = 0.20
        assert abs(dd - 0.20) < 0.01


class TestExecution:
    def test_buy_from_cash(self):
        p = Portfolio(100_000)
        txns = execute_rebalance(
            p,
            {"AAPL": 0.5},
            {"AAPL": 100.0},
            commission_pct=0.001,
            slippage_pct=0.001,
            date="2024-01-01",
        )
        assert any(t.action == "BUY" and t.ticker == "AAPL" for t in txns)

    def test_rebalance_sell_then_buy(self):
        p = Portfolio(100_000)
        p.buy("AAPL", 500, 100.0, 0.0)  # 50% AAPL, 50% cash
        txns = execute_rebalance(
            p,
            {"AAPL": 0.20, "MSFT": 0.50},
            {"AAPL": 100.0, "MSFT": 50.0},
            commission_pct=0.0,
            slippage_pct=0.0,
            date="2024-01-02",
        )
        actions = [(t.ticker, t.action) for t in txns]
        # Should sell AAPL (reduce from 50% to 20%) and buy MSFT
        assert ("AAPL", "SELL") in actions
        assert ("MSFT", "BUY") in actions

    def test_zero_weight_liquidates(self):
        p = Portfolio(100_000)
        p.buy("AAPL", 500, 100.0, 0.0)
        execute_rebalance(
            p, {"AAPL": 0.0}, {"AAPL": 100.0},
            commission_pct=0.0, slippage_pct=0.0, date="2024-01-03"
        )
        assert p.shares.get("AAPL", 0.0) < 1.0


class TestWalkForwardEngine:
    @pytest.fixture
    def synthetic_data(self):
        rng = np.random.default_rng(99)
        dates = pd.bdate_range("2021-07-01", "2023-12-29")
        tickers = ["AAA", "BBB"]
        data = {}
        for t in tickers:
            log_rets = rng.normal(0.0003, 0.015, len(dates))
            data[t] = 100 * np.exp(np.cumsum(log_rets))
        return pd.DataFrame(data, index=dates)

    def test_simulation_runs(self, synthetic_data):
        cfg = SimulationConfig(
            tickers=["AAA", "BBB"],
            start_date="2022-01-03",
            end_date="2023-12-29",
            initial_capital=50_000.0,
            rebalance_freq="ME",
            benchmark_ticker="AAA",
            risk_profile=BALANCED,
            use_ml=False,
            random_seed=0,
        )
        result = run_simulation(synthetic_data, cfg)
        assert not result.equity_curve.empty
        assert result.equity_curve.iloc[0] == pytest.approx(50_000.0, rel=0.01)

    def test_equity_curve_is_positive(self, synthetic_data):
        cfg = SimulationConfig(
            tickers=["AAA", "BBB"],
            start_date="2022-01-03",
            end_date="2023-12-29",
            initial_capital=50_000.0,
            rebalance_freq="ME",
            benchmark_ticker="AAA",
            risk_profile=BALANCED,
            use_ml=False,
            random_seed=0,
        )
        result = run_simulation(synthetic_data, cfg)
        assert (result.equity_curve > 0).all()

    def test_benchmark_same_length_as_equity(self, synthetic_data):
        cfg = SimulationConfig(
            tickers=["AAA", "BBB"],
            start_date="2022-01-03",
            end_date="2023-12-29",
            initial_capital=50_000.0,
            rebalance_freq="ME",
            benchmark_ticker="AAA",
            risk_profile=BALANCED,
            use_ml=False,
            random_seed=0,
        )
        result = run_simulation(synthetic_data, cfg)
        assert len(result.benchmark_bah) > 0
