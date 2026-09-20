"""Market Analysis Agent: real-time quote + recent price trend insights for
a ticker."""
from __future__ import annotations

from src.agents.base import AgentResponse, BaseAgent
from src.core.llm import MissingApiKeyError
from src.utils.market_data import MarketDataClient, MarketDataError


class MarketAnalysisAgent(BaseAgent):
    name = "Market Analysis Agent"
    system_prompt = (
        "You are the Market Analysis Agent, part of a multi-agent financial "
        "education assistant. Given real-time quote data for a ticker, "
        "explain what it means in plain language (price level, day's move, "
        "recent trend) for a beginner. Describe what happened, don't "
        "predict future prices, and never tell the user to buy or sell."
    )

    def __init__(self, llm=None, market_data: MarketDataClient | None = None):
        super().__init__(llm=llm)
        self._market = market_data or MarketDataClient()

    def respond(self, ticker: str, user_question: str | None = None) -> AgentResponse:
        try:
            quote = self._market.get_quote(ticker)
        except MarketDataError as exc:
            return AgentResponse(
                agent=self.name,
                text=f"I couldn't retrieve market data for '{ticker}': {exc}",
                data=None,
            )

        question = user_question or f"What does today's data for {ticker} show?"
        prompt = (
            f"Ticker: {quote['ticker']}\n"
            f"Current price: {quote['price']} {quote.get('currency') or ''}\n"
            f"Previous close: {quote['previous_close']}\n"
            f"Change: {quote['change']} ({quote['change_pct']}%)\n"
            f"Day range: {quote['day_low']} - {quote['day_high']}\n"
            f"Market cap: {quote.get('market_cap')}\n\n"
            f"User question: {question}"
        )
        try:
            text = self._generate(prompt)
        except MissingApiKeyError as exc:
            text = f"Quote data shown below. Narrative analysis unavailable: {exc}"
        return AgentResponse(agent=self.name, text=text, data={"quote": quote})
