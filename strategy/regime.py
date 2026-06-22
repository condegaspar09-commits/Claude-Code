"""
Regime detection: classify each asset and the overall market as
'favourable' or 'unfavourable' based on trend and volatility within
the 6-month walk-forward window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.signals import combined_signal


def annualised_volatility(prices: pd.Series, trading_days: int = 252) -> float:
    """Annualised volatility of log-returns."""
    if len(prices) < 5:
        return float("nan")
    log_rets = np.log(prices / prices.shift(1)).dropna()
    return float(log_rets.std() * np.sqrt(trading_days))


def asset_regime(
    prices: pd.Series,
    ma_window: int,
    momentum_lookback: int,
    signal_threshold: float = 0.01,
    vol_threshold: float = 0.40,
) -> str:
    """
    Return 'favourable' or 'unfavourable' for a single asset.
    Favourable: positive combined signal AND annualised vol below threshold.
    """
    signal = combined_signal(prices, ma_window, momentum_lookback)
    vol = annualised_volatility(prices)

    if np.isnan(signal) or np.isnan(vol):
        return "unfavourable"

    if signal > signal_threshold and vol < vol_threshold:
        return "favourable"
    return "unfavourable"


def market_regime(
    window_prices: pd.DataFrame,
    ma_window: int,
    momentum_lookback: int,
    signal_threshold: float = 0.01,
    vol_threshold: float = 0.40,
    favourable_fraction: float = 0.5,
) -> str:
    """
    Overall market regime: 'favourable' if at least `favourable_fraction`
    of assets are individually in a favourable regime.
    """
    regimes = [
        asset_regime(
            window_prices[t].dropna(),
            ma_window,
            momentum_lookback,
            signal_threshold,
            vol_threshold,
        )
        for t in window_prices.columns
    ]
    fav = sum(r == "favourable" for r in regimes)
    if len(regimes) == 0:
        return "unfavourable"
    return "favourable" if fav / len(regimes) >= favourable_fraction else "unfavourable"


def compute_all_regimes(
    window_prices: pd.DataFrame,
    ma_window: int = 50,
    momentum_lookback: int = 63,
    signal_threshold: float = 0.01,
    vol_threshold: float = 0.40,
) -> dict[str, str]:
    """Return {ticker: regime, '_market': regime} for current window."""
    regimes: dict[str, str] = {}
    for ticker in window_prices.columns:
        regimes[ticker] = asset_regime(
            window_prices[ticker].dropna(),
            ma_window,
            momentum_lookback,
            signal_threshold,
            vol_threshold,
        )
    regimes["_market"] = market_regime(
        window_prices,
        ma_window,
        momentum_lookback,
        signal_threshold,
        vol_threshold,
    )
    return regimes
