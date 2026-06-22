"""
Trend / momentum signals computed strictly within a price window.
All functions receive a slice of price data that already ends at the
current rebalancing date — no look-ahead is possible at this level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_moving_average(prices: pd.Series, window: int) -> pd.Series:
    """Simple moving average over `window` trading days."""
    return prices.rolling(window, min_periods=max(1, window // 2)).mean()


def momentum_signal(prices: pd.Series, lookback: int) -> float:
    """
    Return the cumulative log-return over the last `lookback` days.
    Positive → upward momentum; negative → downward momentum.
    Returns NaN if insufficient data.
    """
    if len(prices) < 2:
        return float("nan")
    lb = min(lookback, len(prices) - 1)
    return float(np.log(prices.iloc[-1] / prices.iloc[-lb - 1]))


def price_vs_ma_signal(prices: pd.Series, ma_window: int) -> float:
    """
    Fraction by which current price exceeds (or falls below) the MA.
    > 0 → price above MA (bullish); < 0 → price below MA (bearish).
    Returns NaN if insufficient data.
    """
    if len(prices) < ma_window // 2:
        return float("nan")
    ma = compute_moving_average(prices, ma_window)
    last_ma = ma.iloc[-1]
    last_price = prices.iloc[-1]
    if pd.isna(last_ma) or last_ma == 0:
        return float("nan")
    return float((last_price - last_ma) / last_ma)


def combined_signal(
    prices: pd.Series,
    ma_window: int,
    momentum_lookback: int,
) -> float:
    """
    Composite signal: average of normalised momentum and price-vs-MA.
    Range roughly [-1, 1]; higher → stronger bullish signal.
    """
    mom = momentum_signal(prices, momentum_lookback)
    pma = price_vs_ma_signal(prices, ma_window)

    values = [v for v in [mom, pma] if not np.isnan(v)]
    if not values:
        return float("nan")
    return float(np.mean(values))


def compute_all_signals(
    window_prices: pd.DataFrame,
    ma_window: int = 50,
    momentum_lookback: int = 63,
) -> pd.Series:
    """
    Given a window_prices DataFrame (rows = dates, cols = tickers),
    compute combined_signal for each ticker.
    Returns a Series {ticker: signal}.
    """
    signals: dict[str, float] = {}
    for ticker in window_prices.columns:
        prices = window_prices[ticker].dropna()
        signals[ticker] = combined_signal(prices, ma_window, momentum_lookback)
    return pd.Series(signals)
