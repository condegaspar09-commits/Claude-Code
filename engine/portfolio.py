"""
Portfolio state tracker.
Maintains cash balance, share positions, cost basis, and P&L.
All monetary values are in the base currency (USD by default).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class Portfolio:
    initial_capital: float
    cash: float = field(init=False)
    shares: Dict[str, float] = field(default_factory=dict)   # {ticker: shares}
    cost_basis: Dict[str, float] = field(default_factory=dict)  # {ticker: total_cost}
    peak_value: float = field(init=False)

    def __post_init__(self) -> None:
        self.cash = self.initial_capital
        self.peak_value = self.initial_capital

    def total_value(self, prices: Dict[str, float]) -> float:
        """Portfolio total value given current prices {ticker: price}."""
        invested = sum(
            self.shares.get(t, 0.0) * p for t, p in prices.items()
        )
        return self.cash + invested

    def position_value(self, ticker: str, price: float) -> float:
        return self.shares.get(ticker, 0.0) * price

    def position_values(self, prices: Dict[str, float]) -> Dict[str, float]:
        return {t: self.position_value(t, prices[t]) for t in prices}

    def unrealised_pnl(self, prices: Dict[str, float]) -> Dict[str, float]:
        pnl: Dict[str, float] = {}
        for ticker, price in prices.items():
            basis = self.cost_basis.get(ticker, 0.0)
            current = self.position_value(ticker, price)
            pnl[ticker] = current - basis
        return pnl

    def current_drawdown(self, prices: Dict[str, float]) -> float:
        """Fraction below the all-time peak (0 = at peak, 0.1 = 10% below)."""
        val = self.total_value(prices)
        if val > self.peak_value:
            self.peak_value = val
        if self.peak_value <= 0:
            return 0.0
        return (self.peak_value - val) / self.peak_value

    def update_peak(self, prices: Dict[str, float]) -> None:
        val = self.total_value(prices)
        if val > self.peak_value:
            self.peak_value = val

    def exposure(self, prices: Dict[str, float]) -> float:
        """Fraction of portfolio currently in equities (0–1)."""
        total = self.total_value(prices)
        if total <= 0:
            return 0.0
        invested = sum(
            self.shares.get(t, 0.0) * p for t, p in prices.items()
        )
        return invested / total

    def buy(self, ticker: str, shares: float, price: float, cost: float) -> None:
        """Record a buy. `cost` is total transaction cost (commission+slippage)."""
        total_paid = shares * price + cost
        if total_paid > self.cash + 1e-6:
            raise ValueError(
                f"Insufficient cash to buy {shares:.4f} {ticker} @ {price:.4f} "
                f"(need {total_paid:.2f}, have {self.cash:.2f})"
            )
        self.shares[ticker] = self.shares.get(ticker, 0.0) + shares
        self.cost_basis[ticker] = self.cost_basis.get(ticker, 0.0) + total_paid
        self.cash -= total_paid

    def sell(self, ticker: str, shares: float, price: float, cost: float) -> None:
        """Record a sell. `cost` is total transaction cost."""
        held = self.shares.get(ticker, 0.0)
        if shares > held + 1e-6:
            shares = held  # Sell whatever we hold (avoid float drift errors)
        proceeds = shares * price - cost
        ratio = shares / held if held > 1e-10 else 1.0
        self.cost_basis[ticker] = self.cost_basis.get(ticker, 0.0) * (1 - ratio)
        self.shares[ticker] = max(0.0, held - shares)
        if self.shares[ticker] < 1e-8:
            self.shares[ticker] = 0.0
            self.cost_basis[ticker] = 0.0
        self.cash += proceeds

    def liquidate_all(self, prices: Dict[str, float], commission: float, slippage: float) -> float:
        """
        Sell all positions at given prices minus costs.
        Returns total proceeds added to cash.
        """
        proceeds = 0.0
        for ticker in list(self.shares.keys()):
            sh = self.shares.get(ticker, 0.0)
            if sh < 1e-8:
                continue
            price = prices.get(ticker, 0.0)
            if price <= 0:
                continue
            eff_price = price * (1 - slippage)
            cost = sh * eff_price * commission
            self.sell(ticker, sh, eff_price, cost)
            proceeds += sh * eff_price - cost
        return proceeds
