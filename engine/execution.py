"""
Trade execution with transaction costs.
Handles commission and slippage, converts target weights into share
orders, and updates the portfolio state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from engine.portfolio import Portfolio


@dataclass
class Transaction:
    date: str
    ticker: str
    action: str        # 'BUY' | 'SELL'
    shares: float
    price: float
    commission: float
    slippage_cost: float
    value: float       # shares * execution_price (before commission)


def execute_rebalance(
    portfolio: Portfolio,
    target_weights: Dict[str, float],
    current_prices: Dict[str, float],
    commission_pct: float = 0.001,
    slippage_pct: float = 0.001,
    date: str = "",
) -> List[Transaction]:
    """
    Rebalance the portfolio to `target_weights`.
    Sells first (releases cash), then buys.

    Args:
        portfolio: mutable portfolio state (modified in place).
        target_weights: {ticker: fraction of total portfolio value} — must sum ≤ 1.
        current_prices: {ticker: latest close price}.
        commission_pct: commission as fraction of trade value.
        slippage_pct: bid-ask slippage as fraction of price.
        date: label for the transaction log.

    Returns:
        List of Transaction records.
    """
    total_value = portfolio.total_value(current_prices)
    transactions: List[Transaction] = []

    # Determine target and current values per ticker
    target_values: Dict[str, float] = {
        t: total_value * w for t, w in target_weights.items()
    }
    current_pos: Dict[str, float] = portfolio.position_values(current_prices)

    # --- SELLS FIRST ---
    for ticker in list(target_weights.keys()):
        price = current_prices.get(ticker)
        if price is None or price <= 0:
            continue
        current_val = current_pos.get(ticker, 0.0)
        target_val = target_values.get(ticker, 0.0)
        delta = target_val - current_val

        if delta < -1.0:  # selling (threshold avoids noise trades)
            sell_val = abs(delta)
            eff_price = price * (1 - slippage_pct)
            shares_to_sell = sell_val / eff_price
            commission = sell_val * commission_pct
            actual_shares = min(shares_to_sell, portfolio.shares.get(ticker, 0.0))
            if actual_shares < 1e-8:
                continue
            portfolio.sell(ticker, actual_shares, eff_price, commission)
            transactions.append(Transaction(
                date=date,
                ticker=ticker,
                action="SELL",
                shares=actual_shares,
                price=eff_price,
                commission=commission,
                slippage_cost=actual_shares * price * slippage_pct,
                value=actual_shares * eff_price,
            ))

    # --- BUYS SECOND (after cash released by sells) ---
    for ticker in list(target_weights.keys()):
        price = current_prices.get(ticker)
        if price is None or price <= 0:
            continue
        current_val = portfolio.position_value(ticker, price)
        target_val = target_values.get(ticker, 0.0)
        delta = target_val - current_val

        if delta > 1.0:  # buying
            eff_price = price * (1 + slippage_pct)
            buy_value = min(delta, portfolio.cash * 0.9995)  # leave tiny buffer
            shares_to_buy = buy_value / (eff_price * (1 + commission_pct))
            if shares_to_buy < 1e-8:
                continue
            commission = shares_to_buy * eff_price * commission_pct
            total_cost = shares_to_buy * eff_price + commission
            if total_cost > portfolio.cash + 1e-6:
                shares_to_buy = (portfolio.cash - 1e-4) / (eff_price * (1 + commission_pct))
                if shares_to_buy < 1e-8:
                    continue
                commission = shares_to_buy * eff_price * commission_pct
            portfolio.buy(ticker, shares_to_buy, eff_price, commission)
            transactions.append(Transaction(
                date=date,
                ticker=ticker,
                action="BUY",
                shares=shares_to_buy,
                price=eff_price,
                commission=commission,
                slippage_cost=shares_to_buy * price * slippage_pct,
                value=shares_to_buy * eff_price,
            ))

    return transactions
