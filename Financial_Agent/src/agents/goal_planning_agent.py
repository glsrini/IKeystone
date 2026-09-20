"""Goal Planning Agent: financial goal setting and projections, tailored to
risk tolerance."""
from __future__ import annotations

from src.agents.base import AgentResponse, BaseAgent
from src.core.config import get_settings
from src.core.llm import MissingApiKeyError
from src.utils.goal_planning import (
    GoalProjection,
    annual_return_for_risk,
    project_growth,
    required_monthly_contribution,
)


class GoalPlanningAgent(BaseAgent):
    name = "Goal Planning Agent"
    system_prompt = (
        "You are the Goal Planning Agent, part of a multi-agent financial "
        "education assistant. Given a financial goal and a projection based "
        "on an assumed constant annual return, explain the numbers in plain "
        "language, stress that the projection is illustrative and not a "
        "guarantee, and suggest general considerations (e.g., increasing "
        "contributions, adjusting the timeline) rather than specific "
        "investment picks."
    )

    def respond(
        self,
        target_amount: float,
        years: float,
        initial_amount: float = 0.0,
        monthly_contribution: float | None = None,
        risk_tolerance: str = "moderate",
    ) -> AgentResponse:
        settings = get_settings()
        annual_return = annual_return_for_risk(risk_tolerance, settings.expected_returns)

        if monthly_contribution is None:
            needed = required_monthly_contribution(
                target_amount, initial_amount, years, annual_return
            )
            projection = project_growth(initial_amount, needed, years, annual_return)
            mode = "solve_for_contribution"
        else:
            needed = monthly_contribution
            projection = project_growth(
                initial_amount, monthly_contribution, years, annual_return
            )
            mode = "project_balance"

        prompt = (
            f"Goal: reach ${target_amount:,.2f} in {years} years "
            f"(risk tolerance: {risk_tolerance}, assumed annual return "
            f"{annual_return * 100:.1f}%).\n"
            f"Starting amount: ${initial_amount:,.2f}\n"
            f"Monthly contribution used: ${needed:,.2f}\n"
            f"Projected final balance: ${projection.final_balance:,.2f}\n"
            f"Total contributed: ${projection.total_contributions:,.2f}\n"
            f"Total investment growth: ${projection.total_growth:,.2f}\n"
            f"Mode: {mode}"
        )
        try:
            text = self._generate(prompt)
        except MissingApiKeyError as exc:
            text = f"Numbers computed below. Narrative guidance unavailable: {exc}"

        return AgentResponse(
            agent=self.name,
            text=text,
            data={
                "projection": projection,
                "monthly_contribution": needed,
                "annual_return": annual_return,
                "mode": mode,
            },
        )
