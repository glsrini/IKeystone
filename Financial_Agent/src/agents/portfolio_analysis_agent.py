"""Portfolio Analysis Agent: reviews a user's holdings and narrates the
resulting metrics."""
from __future__ import annotations

from src.agents.base import AgentResponse, BaseAgent
from src.core.llm import MissingApiKeyError
from src.utils.market_data import MarketDataClient, MarketDataError
from src.utils.portfolio import Holding, PortfolioSummary, analyze_portfolio


class PortfolioAnalysisAgent(BaseAgent):
    name = "Portfolio Analysis Agent"
    system_prompt = (
        "You are the Portfolio Analysis Agent, part of a multi-agent "
        "financial education assistant. Given computed portfolio metrics "
        "(allocation, gain/loss, a diversification score), explain what "
        "they mean in plain language and point out any notable "
        "concentration risk. Educate, don't prescribe specific trades - "
        "frame observations as things to consider, not instructions."
    )

    def __init__(self, llm=None, market_data: MarketDataClient | None = None):
        super().__init__(llm=llm)
        self._market = market_data or MarketDataClient()

    def analyze(self, holdings: list[Holding]) -> PortfolioSummary:
        def get_price(ticker: str) -> float:
            return self._market.get_quote(ticker)["price"]

        return analyze_portfolio(holdings, get_price)

    def respond(self, holdings: list[Holding]) -> AgentResponse:
        try:
            summary = self.analyze(holdings)
        except MarketDataError as exc:
            return AgentResponse(
                agent=self.name,
                text=f"I couldn't price your portfolio: {exc}",
                data=None,
            )

        lines = [
            f"{h.ticker}: {h.shares} shares @ ${h.current_price:.2f} = "
            f"${h.market_value:,.2f} ({h.weight * 100:.1f}% of portfolio, "
            f"gain/loss {h.gain_loss_pct:+.1f}%)"
            for h in summary.holdings
        ]
        prompt = (
            f"Portfolio total value: ${summary.total_market_value:,.2f}\n"
            f"Total gain/loss: ${summary.total_gain_loss:,.2f} "
            f"({summary.total_gain_loss_pct:+.1f}%)\n"
            f"Diversification score (0=concentrated, 1=well diversified): "
            f"{summary.diversification_score:.2f}\n"
            f"Holdings:\n" + "\n".join(lines)
        )
        try:
            text = self._generate(prompt)
        except MissingApiKeyError as exc:
            text = f"Metrics computed below. Narrative insights unavailable: {exc}"
        return AgentResponse(agent=self.name, text=text, data={"summary": summary})
