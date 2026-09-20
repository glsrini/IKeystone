"""Deterministic portfolio math: valuation, allocation, and a diversification
score. Takes a price-lookup function as a dependency so it's testable without
hitting a real market data API.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

PriceLookup = Callable[[str], float]


@dataclass
class Holding:
    ticker: str
    shares: float
    cost_basis: float  # total amount originally paid for this holding


@dataclass
class HoldingResult:
    ticker: str
    shares: float
    cost_basis: float
    current_price: float
    market_value: float
    gain_loss: float
    gain_loss_pct: float
    weight: float  # fraction of total portfolio value, 0-1


@dataclass
class PortfolioSummary:
    holdings: list[HoldingResult]
    total_market_value: float
    total_cost_basis: float
    total_gain_loss: float
    total_gain_loss_pct: float
    diversification_score: float  # 0 (concentrated) - 1 (evenly diversified)


def analyze_portfolio(
    holdings: list[Holding], get_price: PriceLookup
) -> PortfolioSummary:
    if not holdings:
        raise ValueError("Portfolio must contain at least one holding.")

    priced: list[tuple[Holding, float]] = [
        (h, get_price(h.ticker)) for h in holdings
    ]
    total_market_value = sum(h.shares * price for h, price in priced)
    total_cost_basis = sum(h.cost_basis for h, _ in priced)

    results = []
    for h, price in priced:
        market_value = h.shares * price
        gain_loss = market_value - h.cost_basis
        gain_loss_pct = (gain_loss / h.cost_basis * 100) if h.cost_basis else 0.0
        weight = (market_value / total_market_value) if total_market_value else 0.0
        results.append(
            HoldingResult(
                ticker=h.ticker,
                shares=h.shares,
                cost_basis=h.cost_basis,
                current_price=price,
                market_value=market_value,
                gain_loss=gain_loss,
                gain_loss_pct=gain_loss_pct,
                weight=weight,
            )
        )

    total_gain_loss = total_market_value - total_cost_basis
    total_gain_loss_pct = (
        (total_gain_loss / total_cost_basis * 100) if total_cost_basis else 0.0
    )

    # Herfindahl-Hirschman Index (sum of squared weights): 1/n (perfectly
    # even) to 1 (fully concentrated in one holding). We invert and rescale
    # so 1.0 = maximally diversified given the holding count, 0.0 = all in
    # one position.
    hhi = sum(r.weight**2 for r in results)
    n = len(results)
    min_hhi = 1 / n if n else 1
    diversification_score = (
        1 - (hhi - min_hhi) / (1 - min_hhi) if n > 1 and hhi < 1 else (1.0 if n > 1 else 0.0)
    )
    diversification_score = max(0.0, min(1.0, diversification_score))

    return PortfolioSummary(
        holdings=results,
        total_market_value=total_market_value,
        total_cost_basis=total_cost_basis,
        total_gain_loss=total_gain_loss,
        total_gain_loss_pct=total_gain_loss_pct,
        diversification_score=diversification_score,
    )
