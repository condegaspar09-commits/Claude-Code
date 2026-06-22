"""
Walk-forward simulation engine — the critical no-look-ahead loop.

INVARIANT: At rebalancing date T, the strategy may ONLY observe prices
in the half-open interval [T - window_days, T].  Data at T+1 or later
is never accessible.  This is enforced by slicing `all_prices.loc[:T]`
before any strategy call.

The look-ahead test in tests/test_no_lookahead.py verifies this property
by comparing decisions made with the full dataset vs a truncated dataset
and asserting they are identical up to the truncation point.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data.universe import WINDOW_TRADING_DAYS, TRADING_DAYS_PER_YEAR
from engine.execution import Transaction, execute_rebalance
from engine.portfolio import Portfolio
from strategy.optimizer import select_best_params
from strategy.regime import compute_all_regimes
from strategy.risk import (
    RiskProfile,
    apply_exposure_cap,
    check_stop_losses,
    circuit_breaker_triggered,
)
from strategy.signals import compute_all_signals
from strategy.sizing import volatility_weights

logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    equity_curve: pd.Series                     # index=date, value=portfolio value
    drawdown_curve: pd.Series                   # index=date, value=drawdown fraction
    exposure_curve: pd.Series                   # index=date, value=equity exposure
    transactions: List[Transaction]
    rebalance_dates: List[pd.Timestamp]
    params_history: List[Tuple[pd.Timestamp, int, int]]  # (date, ma_window, mom_lb)
    benchmark_bah: pd.Series                    # buy-and-hold SPY
    benchmark_ew: pd.Series                     # equal-weight buy-and-hold universe


@dataclass
class SimulationConfig:
    tickers: List[str]
    start_date: str
    end_date: str
    initial_capital: float = 100_000.0
    rebalance_freq: str = "W"        # pandas offset alias: 'W', 'ME', 'D'
    window_days: int = WINDOW_TRADING_DAYS   # 126 trading days ≈ 6 months
    commission_pct: float = 0.001
    slippage_pct: float = 0.001
    risk_profile: Optional[RiskProfile] = None
    benchmark_ticker: str = "SPY"
    use_ml: bool = False
    random_seed: int = 42


def run_simulation(
    all_prices: pd.DataFrame,
    config: SimulationConfig,
) -> SimulationResult:
    """
    Run the walk-forward simulation.

    `all_prices` is a wide DataFrame (index=date, columns=tickers) covering
    the full simulation period plus warm-up (window_days before start_date).
    The engine slices this per rebalancing date — it never passes future data
    to any strategy function.

    Args:
        all_prices: Full price history; the engine controls access to it.
        config: Simulation parameters.

    Returns:
        SimulationResult with equity curve, transactions, etc.
    """
    np.random.seed(config.random_seed)

    from strategy.risk import get_risk_profile, BALANCED
    risk = config.risk_profile or BALANCED

    # ── Identify rebalancing dates ────────────────────────────────────────────
    sim_start = pd.Timestamp(config.start_date)
    sim_end = pd.Timestamp(config.end_date)
    trading_dates = all_prices.index[
        (all_prices.index >= sim_start) & (all_prices.index <= sim_end)
    ]

    if len(trading_dates) == 0:
        raise ValueError("No trading dates in simulation range.")

    # Generate rebalancing schedule
    date_range = pd.date_range(sim_start, sim_end, freq=config.rebalance_freq)
    rebalance_dates = sorted(
        set(trading_dates[trading_dates.searchsorted(d, side="right") - 1]
            for d in date_range
            if sim_start <= d <= sim_end)
    )
    rebalance_dates = [d for d in rebalance_dates if d in all_prices.index]

    # ── Initialise portfolio & tracking structures ────────────────────────────
    portfolio = Portfolio(initial_capital=config.initial_capital)
    equity_curve: Dict[pd.Timestamp, float] = {}
    drawdown_curve: Dict[pd.Timestamp, float] = {}
    exposure_curve: Dict[pd.Timestamp, float] = {}
    all_transactions: List[Transaction] = []
    params_history: List[Tuple[pd.Timestamp, int, int]] = []

    circuit_breaker_active = False

    # ── Daily loop ────────────────────────────────────────────────────────────
    for date in trading_dates:
        current_prices: Dict[str, float] = {
            t: float(all_prices.loc[date, t])
            for t in config.tickers
            if t in all_prices.columns and not np.isnan(all_prices.loc[date, t])
        }
        if not current_prices:
            continue

        # Update peak / record equity
        portfolio.update_peak(current_prices)
        port_val = portfolio.total_value(current_prices)
        dd = portfolio.current_drawdown(current_prices)
        equity_curve[date] = port_val
        drawdown_curve[date] = dd
        exposure_curve[date] = portfolio.exposure(current_prices)

        # ── Circuit-breaker check ─────────────────────────────────────────────
        if circuit_breaker_triggered(portfolio.peak_value, port_val, risk.drawdown_limit):
            if not circuit_breaker_active:
                logger.info(f"{date.date()} Circuit-breaker triggered (DD={dd:.1%}); liquidating.")
                portfolio.liquidate_all(current_prices, config.commission_pct, config.slippage_pct)
                circuit_breaker_active = True
            continue  # Skip rebalancing while circuit-breaker is on

        # ── Stop-loss checks ──────────────────────────────────────────────────
        stop_triggers = check_stop_losses(
            portfolio.position_values(current_prices),
            portfolio.cost_basis,
            risk.stop_loss_pct,
        )
        for ticker, triggered in stop_triggers.items():
            if triggered and portfolio.shares.get(ticker, 0.0) > 1e-8:
                logger.info(f"{date.date()} Stop-loss for {ticker}.")
                price = current_prices.get(ticker, 0.0)
                if price > 0:
                    eff_price = price * (1 - config.slippage_pct)
                    sh = portfolio.shares[ticker]
                    cost = sh * eff_price * config.commission_pct
                    portfolio.sell(ticker, sh, eff_price, cost)
                    all_transactions.append(Transaction(
                        date=str(date.date()),
                        ticker=ticker,
                        action="SELL",
                        shares=sh,
                        price=eff_price,
                        commission=cost,
                        slippage_cost=sh * price * config.slippage_pct,
                        value=sh * eff_price,
                    ))

        # Reset circuit-breaker if portfolio recovered somewhat
        if circuit_breaker_active and dd < risk.drawdown_limit * 0.5:
            circuit_breaker_active = False

        # ── Rebalancing ───────────────────────────────────────────────────────
        if date not in rebalance_dates:
            continue

        # CRITICAL: slice prices to [date - window, date] — no future data
        window_start = _offset_by_trading_days(
            all_prices.index, date, -config.window_days
        )
        # all_prices.loc[:date] is already safe; the window_start bound
        # prevents using very old data, and the upper bound `date` is
        # inclusive — future rows are never selected.
        window_prices = all_prices.loc[window_start:date, config.tickers].copy()

        if len(window_prices) < 20:  # Not enough history yet
            continue

        # Walk-forward parameter selection (uses only window_prices)
        ma_window, mom_lb = select_best_params(window_prices)
        params_history.append((date, ma_window, mom_lb))

        # Regime detection (uses only window_prices)
        regimes = compute_all_regimes(window_prices, ma_window, mom_lb)

        # Position sizing (uses only window_prices)
        raw_weights = volatility_weights(
            window_prices,
            regimes,
            vol_target=risk.vol_target,
            max_position_weight=risk.max_position_weight,
        )

        # Apply total exposure cap
        weights = apply_exposure_cap(raw_weights, risk.max_total_exposure)

        # Optional: ML signal overlay
        if config.use_ml:
            weights = _apply_ml_overlay(weights, window_prices, regimes)

        # Execute trades
        txns = execute_rebalance(
            portfolio,
            weights,
            current_prices,
            commission_pct=config.commission_pct,
            slippage_pct=config.slippage_pct,
            date=str(date.date()),
        )
        all_transactions.extend(txns)

    # ── Build output series ───────────────────────────────────────────────────
    equity_s = pd.Series(equity_curve).sort_index()
    drawdown_s = pd.Series(drawdown_curve).sort_index()
    exposure_s = pd.Series(exposure_curve).sort_index()

    # ── Benchmarks ────────────────────────────────────────────────────────────
    bah_spy = _buy_and_hold(
        all_prices,
        [config.benchmark_ticker],
        sim_start,
        sim_end,
        config.initial_capital,
        config.commission_pct,
        config.slippage_pct,
    )
    bah_ew = _buy_and_hold(
        all_prices,
        config.tickers,
        sim_start,
        sim_end,
        config.initial_capital,
        config.commission_pct,
        config.slippage_pct,
    )

    return SimulationResult(
        equity_curve=equity_s,
        drawdown_curve=drawdown_s,
        exposure_curve=exposure_s,
        transactions=all_transactions,
        rebalance_dates=rebalance_dates,
        params_history=params_history,
        benchmark_bah=bah_spy,
        benchmark_ew=bah_ew,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _offset_by_trading_days(
    all_dates: pd.DatetimeIndex,
    ref_date: pd.Timestamp,
    n: int,
) -> pd.Timestamp:
    """
    Return the trading date that is `n` trading days before `ref_date`.
    If `n` is negative, go back; positive, go forward.
    Clamps to the available range.
    """
    idx = all_dates.searchsorted(ref_date, side="right") - 1
    target_idx = max(0, idx + n)
    return all_dates[target_idx]


def _buy_and_hold(
    all_prices: pd.DataFrame,
    tickers: List[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    capital: float,
    commission_pct: float,
    slippage_pct: float,
) -> pd.Series:
    """
    Simulate equal-weight buy-and-hold from `start` to `end`.
    Buys on the first available date, sells on the last.
    """
    available = [t for t in tickers if t in all_prices.columns]
    if not available:
        return pd.Series(dtype=float)

    prices = all_prices.loc[start:end, available].dropna(how="all")
    if prices.empty:
        return pd.Series(dtype=float)

    first_prices = prices.iloc[0]
    weight = 1.0 / len(available)
    shares: Dict[str, float] = {}
    remaining_cash = capital

    for ticker in available:
        eff_price = float(first_prices[ticker]) * (1 + slippage_pct)
        target_value = capital * weight
        sh = target_value / (eff_price * (1 + commission_pct))
        cost = sh * eff_price * commission_pct
        total_cost = sh * eff_price + cost
        if total_cost > remaining_cash:
            sh = remaining_cash / (eff_price * (1 + commission_pct))
        shares[ticker] = sh
        remaining_cash -= sh * eff_price + sh * eff_price * commission_pct

    def portfolio_value(row: pd.Series) -> float:
        return remaining_cash + sum(
            shares.get(t, 0.0) * float(row[t])
            for t in available
            if not np.isnan(row[t])
        )

    return prices.apply(portfolio_value, axis=1)


def _apply_ml_overlay(
    weights: Dict[str, float],
    window_prices: pd.DataFrame,
    regimes: Dict[str, str],
) -> Dict[str, float]:
    """
    Optional ML overlay: train a logistic regression on window_prices
    features to predict next-period direction. Scale weights by
    predicted probability. Only activates if scikit-learn is available.
    The model is trained ONLY on window_prices — no future data.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return weights

    adjusted = dict(weights)
    for ticker in window_prices.columns:
        if weights.get(ticker, 0.0) <= 0:
            continue
        prices = window_prices[ticker].dropna()
        if len(prices) < 30:
            continue

        try:
            X, y = _build_ml_features(prices)
            if len(X) < 20 or y.sum() == 0 or (1 - y).sum() == 0:
                continue

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            # Very small C to regularise heavily (avoids overfitting on 126 obs)
            clf = LogisticRegression(C=0.1, max_iter=200, random_state=42)
            clf.fit(X_scaled[:-1], y[1:])  # predict next day's direction

            # Predict on latest feature row
            last_feat = scaler.transform(X[-1:])
            prob_up = float(clf.predict_proba(last_feat)[0, 1])
            # Scale weight: 0.5 → no change, >0.5 → scale up, <0.5 → scale down
            scale = 2.0 * prob_up  # 0=off, 1=unchanged, 2=double
            adjusted[ticker] = weights[ticker] * np.clip(scale, 0.0, 1.5)
        except Exception:
            pass

    return adjusted


def _build_ml_features(prices: pd.Series):
    """Build feature matrix from log-returns for logistic regression."""
    log_rets = np.log(prices / prices.shift(1)).dropna().values
    if len(log_rets) < 10:
        return np.array([]), np.array([])

    # Features: [ret_t, ret_t-1, ret_t-2, rolling_vol_5, rolling_vol_21]
    n = len(log_rets)
    rows = []
    for i in range(21, n):
        row = [
            log_rets[i],
            log_rets[i - 1],
            log_rets[i - 2],
            log_rets[max(0, i - 5): i].std(),
            log_rets[max(0, i - 21): i].std(),
        ]
        rows.append(row)

    X = np.array(rows)
    y = (log_rets[21:] > 0).astype(int)
    return X, y
