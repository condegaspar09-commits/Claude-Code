"""
Risk level definitions and portfolio-level risk controls.
Three preset levels map to volatility target, max position size,
max total exposure, stop-loss per position, and drawdown circuit-breaker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

RISK_PROFILES: Dict[str, "RiskProfile"] = {}


@dataclass
class RiskProfile:
    name: str
    vol_target: float          # Annualised portfolio vol target (e.g. 0.08)
    max_position_weight: float # Max weight per single asset (e.g. 0.20)
    max_total_exposure: float  # Max fraction of portfolio invested (e.g. 0.80)
    stop_loss_pct: float       # Exit position if loss exceeds this (e.g. 0.10)
    drawdown_limit: float      # Circuit-breaker: go cash if port DD > this


def _register(profile: RiskProfile) -> RiskProfile:
    RISK_PROFILES[profile.name] = profile
    return profile


CONSERVATIVE = _register(RiskProfile(
    name="conservador",
    vol_target=0.06,
    max_position_weight=0.15,
    max_total_exposure=0.60,
    stop_loss_pct=0.08,
    drawdown_limit=0.10,
))

BALANCED = _register(RiskProfile(
    name="equilibrado",
    vol_target=0.12,
    max_position_weight=0.25,
    max_total_exposure=0.85,
    stop_loss_pct=0.12,
    drawdown_limit=0.15,
))

AGGRESSIVE = _register(RiskProfile(
    name="agressivo",
    vol_target=0.20,
    max_position_weight=0.35,
    max_total_exposure=1.00,
    stop_loss_pct=0.18,
    drawdown_limit=0.25,
))


def get_risk_profile(name: str) -> RiskProfile:
    key = name.lower()
    if key not in RISK_PROFILES:
        raise ValueError(
            f"Unknown risk profile '{name}'. "
            f"Valid options: {list(RISK_PROFILES)}"
        )
    return RISK_PROFILES[key]


def apply_exposure_cap(
    weights: Dict[str, float],
    max_total_exposure: float,
) -> Dict[str, float]:
    """Scale all weights down uniformly if total exceeds the cap."""
    total = sum(weights.values())
    if total > max_total_exposure and total > 0:
        factor = max_total_exposure / total
        return {t: w * factor for t, w in weights.items()}
    return dict(weights)


def check_stop_losses(
    positions: Dict[str, float],       # {ticker: current_value}
    cost_basis: Dict[str, float],       # {ticker: average_cost_per_share * shares}
    stop_loss_pct: float,
) -> Dict[str, bool]:
    """
    Return {ticker: True} for positions that have breached the stop-loss.
    `positions` values are current market value; `cost_basis` are entry values.
    """
    triggered: Dict[str, bool] = {}
    for ticker in positions:
        basis = cost_basis.get(ticker, 0.0)
        if basis <= 0:
            triggered[ticker] = False
            continue
        loss_pct = (positions[ticker] - basis) / basis
        triggered[ticker] = loss_pct < -stop_loss_pct
    return triggered


def circuit_breaker_triggered(
    peak_value: float,
    current_value: float,
    drawdown_limit: float,
) -> bool:
    """True if portfolio has fallen more than `drawdown_limit` from its peak."""
    if peak_value <= 0:
        return False
    drawdown = (peak_value - current_value) / peak_value
    return drawdown > drawdown_limit
