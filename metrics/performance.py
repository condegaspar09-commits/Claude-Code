"""
Performance metrics computed from an equity curve (pd.Series, index=date).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def total_return(equity: pd.Series) -> float:
    """Total return fraction (e.g. 0.25 = 25%)."""
    if equity.empty or equity.iloc[0] == 0:
        return float("nan")
    return float(equity.iloc[-1] / equity.iloc[0] - 1)


def cagr(equity: pd.Series) -> float:
    """Compound annual growth rate."""
    if equity.empty or equity.iloc[0] == 0:
        return float("nan")
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def annualised_volatility(equity: pd.Series) -> float:
    rets = daily_returns(equity)
    if rets.empty:
        return float("nan")
    return float(rets.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(equity: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Annualised Sharpe using a fixed risk-free rate."""
    rets = daily_returns(equity)
    if len(rets) < 2:
        return float("nan")
    rf_daily = risk_free_rate / TRADING_DAYS
    excess = rets - rf_daily
    std = excess.std()
    if std < 1e-10:
        return float("nan")
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def sortino_ratio(equity: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Annualised Sortino using downside deviation."""
    rets = daily_returns(equity)
    if len(rets) < 2:
        return float("nan")
    rf_daily = risk_free_rate / TRADING_DAYS
    excess = rets - rf_daily
    downside = excess[excess < 0]
    if len(downside) < 2:
        return float("nan")
    downside_std = downside.std()
    if downside_std < 1e-10:
        return float("nan")
    return float(excess.mean() / downside_std * np.sqrt(TRADING_DAYS))


def max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown fraction."""
    if equity.empty:
        return float("nan")
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    return float(dd.min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Per-day drawdown from running peak (all values ≤ 0)."""
    if equity.empty:
        return pd.Series(dtype=float)
    roll_max = equity.cummax()
    return (equity - roll_max) / roll_max


def win_rate(equity: pd.Series) -> float:
    """Fraction of trading days with positive return."""
    rets = daily_returns(equity)
    if rets.empty:
        return float("nan")
    return float((rets > 0).mean())


def num_transactions(transactions: list) -> int:
    return len(transactions)


def compute_all_metrics(
    equity: pd.Series,
    transactions: list,
    risk_free_rate: float = 0.02,
) -> Dict[str, float]:
    """Convenience wrapper that returns all metrics in one dict."""
    return {
        "total_return": total_return(equity),
        "cagr": cagr(equity),
        "annualised_vol": annualised_volatility(equity),
        "sharpe": sharpe_ratio(equity, risk_free_rate),
        "sortino": sortino_ratio(equity, risk_free_rate),
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate(equity),
        "num_transactions": float(num_transactions(transactions)),
    }
