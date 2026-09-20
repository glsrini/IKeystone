import pytest

from src.utils.goal_planning import (
    annual_return_for_risk,
    project_growth,
    required_monthly_contribution,
)

EXPECTED_RETURNS = {"conservative": 0.04, "moderate": 0.06, "aggressive": 0.08}


def test_annual_return_for_risk_known_and_unknown():
    assert annual_return_for_risk("moderate", EXPECTED_RETURNS) == 0.06
    assert annual_return_for_risk("MODERATE", EXPECTED_RETURNS) == 0.06
    with pytest.raises(ValueError):
        annual_return_for_risk("yolo", EXPECTED_RETURNS)


def test_required_monthly_contribution_matches_projection():
    target = 50_000
    years = 10
    rate = 0.06

    needed = required_monthly_contribution(target, 0.0, years, rate)
    projection = project_growth(0.0, needed, years, rate)

    assert projection.final_balance == pytest.approx(target, rel=1e-6)


def test_required_contribution_is_zero_when_target_already_met():
    needed = required_monthly_contribution(1_000, 5_000, 5, 0.06)
    assert needed == 0.0


def test_project_growth_with_zero_return_is_simple_sum():
    projection = project_growth(1000.0, 100.0, 1, 0.0)
    assert projection.final_balance == pytest.approx(1000.0 + 100.0 * 12)
    assert projection.total_growth == pytest.approx(0.0)


def test_project_growth_rejects_nonpositive_years():
    with pytest.raises(ValueError):
        project_growth(0, 100, 0, 0.05)
