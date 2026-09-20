"""News Synthesizer Agent: summarizes and contextualizes recent news for a
ticker."""
from __future__ import annotations

from src.agents.base import AgentResponse, BaseAgent
from src.core.llm import MissingApiKeyError
from src.utils.market_data import MarketDataClient, MarketDataError


class NewsSynthesizerAgent(BaseAgent):
    name = "News Synthesizer Agent"
    system_prompt = (
        "You are the News Synthesizer Agent, part of a multi-agent financial "
        "education assistant. Given a list of recent headlines for a "
        "ticker, summarize the key themes in plain language and note where "
        "there is a mix of good and bad news. Attribute claims to their "
        "source publisher, stay neutral, and never tell the user to buy or "
        "sell based on the news."
    )

    def __init__(self, llm=None, market_data: MarketDataClient | None = None):
        super().__init__(llm=llm)
        self._market = market_data or MarketDataClient()

    def respond(self, ticker: str) -> AgentResponse:
        try:
            articles = self._market.get_news(ticker)
        except MarketDataError as exc:
            return AgentResponse(
                agent=self.name,
                text=f"I couldn't retrieve news for '{ticker}': {exc}",
                data=None,
            )

        if not articles:
            return AgentResponse(
                agent=self.name,
                text=f"No recent news found for '{ticker}'.",
                data={"articles": []},
            )

        headlines = "\n".join(
            f"- {a['title']} ({a['publisher']})" for a in articles
        )
        prompt = f"Recent headlines for {ticker}:\n{headlines}\n\nSummarize the key themes."
        try:
            text = self._generate(prompt)
        except MissingApiKeyError as exc:
            text = f"Headlines listed below. Narrative summary unavailable: {exc}"
        return AgentResponse(agent=self.name, text=text, data={"articles": articles})
