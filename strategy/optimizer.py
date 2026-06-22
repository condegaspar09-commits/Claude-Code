"""
Walk-forward parameter optimiser.
At each rebalancing date, search a small grid of (ma_window, momentum_lookback)
pairs and return the combination that maximises the Sharpe ratio computed
EXCLUSIVELY on the previous 6-month window — no future data is ever used.
The grid is intentionally small to avoid overfitting on ~126 observations.
"""

from __future__ import annotations

import itertools
from typing import Optional, Tuple

import numpy as np
import pandas as pd

# Small grid to limit overfitting risk on a short window
MA_WINDOWS = [20, 40, 60]
MOMENTUM_LOOKBACKS = [21, 42, 63]

TRADING_DAYS_PER_YEAR = 252


def _in_window_sharpe(
    prices: pd.DataFrame,
    ma_window: int,
    momentum_lookback: int,
) -> float:
    """
    Simulate a naïve price-vs-MA long/cash strategy on `prices` and
    return its Sharpe ratio. Used only for parameter selection, not
    for actual trade decisions.
    """
    # Use equal-weight combination of individual signals
    from strategy.signals import price_vs_ma_signal

    signals_by_date: list[float] = []
    date_index = prices.index

    # Need at least ma_window days to compute a signal
    start_ix = max(ma_window, momentum_lookback)
    if start_ix >= len(prices):
        return -np.inf

    daily_returns: list[float] = []
    for i in range(start_ix, len(prices)):
        price_slice = prices.iloc[: i + 1]
        signals = []
        for ticker in prices.columns:
            s = price_vs_ma_signal(price_slice[ticker].dropna(), ma_window)
            if not np.isnan(s):
                signals.append(1.0 if s > 0 else 0.0)
        avg_exposure = float(np.mean(signals)) if signals else 0.0

        # Proxy return: equal-weight portfolio return, scaled by exposure
        rets = prices.pct_change().iloc[i]
        port_ret = float(rets.mean()) * avg_exposure
        daily_returns.append(port_ret)

    if len(daily_returns) < 10:
        return -np.inf

    arr = np.array(daily_returns)
    std = arr.std()
    if std < 1e-10:
        return -np.inf
    sharpe = arr.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR)
    return float(sharpe)


def select_best_params(
    window_prices: pd.DataFrame,
) -> Tuple[int, int]:
    """
    Given a 6-month price window, return the (ma_window, momentum_lookback)
    that maximised in-sample Sharpe on that window.

    IMPORTANT: `window_prices` must already be sliced to [t-6m, t];
    this function never sees data outside that range.
    """
    best_sharpe = -np.inf
    best_params: Tuple[int, int] = (MA_WINDOWS[0], MOMENTUM_LOOKBACKS[0])

    for ma_w, mom_lb in itertools.product(MA_WINDOWS, MOMENTUM_LOOKBACKS):
        sharpe = _in_window_sharpe(window_prices, ma_w, mom_lb)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_params = (ma_w, mom_lb)

    return best_params
