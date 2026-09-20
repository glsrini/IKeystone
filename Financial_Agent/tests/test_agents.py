import pytest
from langchain_core.embeddings import Embeddings

from src.agents.finance_qa_agent import FinanceQAAgent
from src.agents.goal_planning_agent import GoalPlanningAgent
from src.agents.market_analysis_agent import MarketAnalysisAgent
from src.agents.news_synthesizer_agent import NewsSynthesizerAgent
from src.agents.portfolio_analysis_agent import PortfolioAnalysisAgent
from src.agents.tax_education_agent import TaxEducationAgent
from src.core.config import get_settings
from src.rag.vector_store import KnowledgeBase
from src.utils.portfolio import Holding


class FakeEmbeddings(Embeddings):
    def _vector(self, text: str) -> list[float]:
        h = abs(hash(text))
        return [((h >> (8 * i)) & 0xFF) / 255.0 for i in range(16)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def build_fake_knowledge_base() -> KnowledgeBase:
    kb = KnowledgeBase(embeddings=FakeEmbeddings(), settings=get_settings())
    kb.build(persist=False)
    return kb


class FakeLLM:
    def invoke(self, messages):
        class Result:
            content = "narrative text"

        return Result()


class FakeMarket:
    def __init__(self, prices):
        self._prices = prices

    def get_quote(self, ticker):
        return {"price": self._prices[ticker]}


def test_goal_planning_agent_uses_injected_llm():
    agent = GoalPlanningAgent(llm=FakeLLM())
    response = agent.respond(target_amount=50_000, years=10, risk_tolerance="moderate")

    assert response.text == "narrative text"
    assert response.data["monthly_contribution"] > 0
    assert response.data["projection"].final_balance == pytest.approx(50_000, rel=1e-6)


def test_goal_planning_agent_degrades_gracefully_without_api_key(monkeypatch):
    # No llm injected and no key configured -> BaseAgent.llm raises
    # MissingApiKeyError; respond() should still return computed data.
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    agent = GoalPlanningAgent()

    response = agent.respond(target_amount=10_000, years=5, risk_tolerance="conservative")

    assert "unavailable" in response.text.lower()
    assert response.data["projection"].final_balance == pytest.approx(10_000, rel=1e-6)


def test_portfolio_analysis_agent_uses_injected_llm():
    market = FakeMarket({"AAPL": 180.0, "BND": 75.0})
    agent = PortfolioAnalysisAgent(llm=FakeLLM(), market_data=market)
    holdings = [
        Holding(ticker="AAPL", shares=10, cost_basis=1500.0),
        Holding(ticker="BND", shares=20, cost_basis=1600.0),
    ]

    response = agent.respond(holdings)

    assert response.text == "narrative text"
    assert response.data["summary"].total_market_value == pytest.approx(1800 + 1500)


def test_portfolio_analysis_agent_degrades_gracefully_without_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    market = FakeMarket({"AAPL": 180.0})
    agent = PortfolioAnalysisAgent(market_data=market)
    holdings = [Holding(ticker="AAPL", shares=10, cost_basis=1500.0)]

    response = agent.respond(holdings)

    assert "unavailable" in response.text.lower()
    assert response.data["summary"].total_market_value == pytest.approx(1800.0)


def test_finance_qa_agent_grounds_answer_with_citations():
    agent = FinanceQAAgent(llm=FakeLLM(), knowledge_base=build_fake_knowledge_base())

    response = agent.respond("What is diversification?")

    assert response.text == "narrative text"
    assert len(response.citations) > 0
    assert all(c.title for c in response.citations)


def test_finance_qa_agent_without_knowledge_base_has_no_citations():
    agent = FinanceQAAgent(llm=FakeLLM())

    response = agent.respond("What is diversification?")

    assert response.citations == []


def test_tax_education_agent_grounds_answer_with_citations():
    agent = TaxEducationAgent(llm=FakeLLM(), knowledge_base=build_fake_knowledge_base())

    response = agent.respond("How is a Roth IRA taxed?")

    assert response.text == "narrative text"
    assert len(response.citations) > 0


class FakeMarketWithQuoteAndNews:
    def get_quote(self, ticker):
        return {
            "ticker": ticker,
            "price": 150.0,
            "previous_close": 148.0,
            "change": 2.0,
            "change_pct": 1.35,
            "day_high": 151.0,
            "day_low": 147.0,
            "market_cap": 2_000_000_000,
            "currency": "USD",
        }

    def get_news(self, ticker):
        return [{"title": "Beats earnings", "publisher": "Reuters", "link": "", "published": ""}]


def test_market_analysis_agent_success_path():
    agent = MarketAnalysisAgent(llm=FakeLLM(), market_data=FakeMarketWithQuoteAndNews())

    response = agent.respond("AAPL")

    assert response.text == "narrative text"
    assert response.data["quote"]["price"] == 150.0


def test_news_synthesizer_agent_success_path():
    agent = NewsSynthesizerAgent(llm=FakeLLM(), market_data=FakeMarketWithQuoteAndNews())

    response = agent.respond("AAPL")

    assert response.text == "narrative text"
    assert len(response.data["articles"]) == 1
