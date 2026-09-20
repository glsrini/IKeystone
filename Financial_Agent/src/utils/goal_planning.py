"""Deterministic goal-planning math: future value projections and the
monthly contribution required to hit a target. Pure math, no LLM or network
calls, so it's fully unit-testable.
"""
from __future__ import annotations

from dataclasses import dataclass

RISK_PROFILES = ("conservative", "moderate", "aggressive")


@dataclass
class GoalProjection:
    months: list[int]
    balances: list[float]
    final_balance: float
    total_contributions: float
    total_growth: float


def annual_return_for_risk(risk_tolerance: str, expected_returns: dict) -> float:
    risk_tolerance = risk_tolerance.lower().strip()
    if risk_tolerance not in expected_returns:
        raise ValueError(
            f"Unknown risk tolerance '{risk_tolerance}'. "
            f"Expected one of {list(expected_returns)}."
        )
    return expected_returns[risk_tolerance]


def project_growth(
    initial_amount: float,
    monthly_contribution: float,
    years: float,
    annual_return: float,
) -> GoalProjection:
    """Projects portfolio balance month-by-month under a constant assumed
    annual return, compounded monthly. This is an illustrative projection,
    not a guarantee - real returns vary."""
    if years <= 0:
        raise ValueError("years must be positive.")
    monthly_rate = annual_return / 12
    n_months = round(years * 12)

    months = [0]
    balances = [initial_amount]
    balance = initial_amount
    for month in range(1, n_months + 1):
        balance = balance * (1 + monthly_rate) + monthly_contribution
        months.append(month)
        balances.append(balance)

    total_contributions = initial_amount + monthly_contribution * n_months
    return GoalProjection(
        months=months,
        balances=balances,
        final_balance=balance,
        total_contributions=total_contributions,
        total_growth=balance - total_contributions,
    )


def required_monthly_contribution(
    target_amount: float,
    initial_amount: float,
    years: float,
    annual_return: float,
) -> float:
    """Solves for the level monthly contribution needed to reach
    target_amount in `years`, given a starting amount and assumed constant
    annual return."""
    if years <= 0:
        raise ValueError("years must be positive.")
    if target_amount <= initial_amount:
        return 0.0

    monthly_rate = annual_return / 12
    n_months = round(years * 12)
    fv_of_initial = initial_amount * (1 + monthly_rate) ** n_months

    remaining = target_amount - fv_of_initial
    if remaining <= 0:
        return 0.0

    if monthly_rate == 0:
        return remaining / n_months

    annuity_factor = ((1 + monthly_rate) ** n_months - 1) / monthly_rate
    return remaining / annuity_factor
