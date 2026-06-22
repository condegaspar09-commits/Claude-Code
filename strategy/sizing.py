"""
Volatility-targeted position sizing.
Exposure per asset is inversely proportional to its recent annualised
volatility, scaled to hit a portfolio-level volatility target.
Unfavourable-regime assets receive zero allocation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategy.regime import annualised_volatility

TINY = 1e-8


def volatility_weights(
    window_prices: pd.DataFrame,
    regimes: dict[str, str],
    vol_target: float,
    max_position_weight: float,
    trading_days: int = 252,
) -> dict[str, float]:
    """
    Compute target portfolio weights using inverse-vol sizing.

    Only assets in 'favourable' regime receive positive weight.
    Weights are capped at `max_position_weight` and re-normalised so
    total weight ≤ 1 (remainder stays as cash).

    Args:
        window_prices: price history up to rebalancing date.
        regimes: {ticker: 'favourable'|'unfavourable', '_market': ...}.
        vol_target: desired annualised portfolio volatility (e.g. 0.10).
        max_position_weight: cap per single position (e.g. 0.25).
        trading_days: trading days per year.

    Returns:
        {ticker: weight} where weights sum to ≤ 1.
    """
    # If overall market is unfavourable, go 100% cash
    if regimes.get("_market") == "unfavourable":
        return {t: 0.0 for t in window_prices.columns}

    raw_inv_vol: dict[str, float] = {}
    for ticker in window_prices.columns:
        if regimes.get(ticker) != "favourable":
            continue
        prices = window_prices[ticker].dropna()
        vol = annualised_volatility(prices, trading_days)
        if np.isnan(vol) or vol < TINY:
            continue
        raw_inv_vol[ticker] = 1.0 / vol

    if not raw_inv_vol:
        return {t: 0.0 for t in window_prices.columns}

    total_inv_vol = sum(raw_inv_vol.values())

    # Compute uncapped weights proportional to 1/vol
    uncapped: dict[str, float] = {
        t: v / total_inv_vol for t, v in raw_inv_vol.items()
    }

    # Estimate portfolio vol if we were fully invested with these weights
    # and scale them so the portfolio hits vol_target
    # Approximation: assume diagonal covariance (ignores correlations)
    port_vol = _approx_port_vol(uncapped, window_prices, trading_days)
    scale = vol_target / port_vol if port_vol > TINY else 1.0

    scaled: dict[str, float] = {t: w * scale for t, w in uncapped.items()}

    # Cap individual positions
    weights: dict[str, float] = {
        t: min(w, max_position_weight) for t, w in scaled.items()
    }

    # Do NOT re-normalise above 1; surplus = cash
    total = sum(weights.values())
    if total > 1.0:
        # Re-scale down to keep total ≤ 1
        factor = 1.0 / total
        weights = {t: w * factor for t, w in weights.items()}

    # Fill missing tickers with 0
    for ticker in window_prices.columns:
        weights.setdefault(ticker, 0.0)

    return weights


def _approx_port_vol(
    weights: dict[str, float],
    window_prices: pd.DataFrame,
    trading_days: int,
) -> float:
    """
    Diagonal-covariance approximation of portfolio annualised volatility.
    Ignores cross-asset correlations; fast and sufficient for scaling.
    """
    port_var = 0.0
    for ticker, w in weights.items():
        if ticker not in window_prices.columns:
            continue
        prices = window_prices[ticker].dropna()
        vol = annualised_volatility(prices, trading_days)
        if not np.isnan(vol):
            port_var += (w * vol) ** 2
    return float(np.sqrt(port_var))
