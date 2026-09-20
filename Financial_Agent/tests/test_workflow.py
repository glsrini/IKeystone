from src.agents.finance_qa_agent import FinanceQAAgent
from src.agents.market_analysis_agent import MarketAnalysisAgent
from src.agents.news_synthesizer_agent import NewsSynthesizerAgent
from src.agents.tax_education_agent import TaxEducationAgent
from src.utils.market_data import MarketDataError
from src.workflow.graph import ChatWorkflow


class FakeLLM:
    def __init__(self, reply="fake response"):
        self.reply = reply
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)

        class Result:
            content = self.reply

        return Result()


class FakeMarket:
    def get_quote(self, ticker):
        raise MarketDataError("network disabled in test")

    def get_news(self, ticker):
        raise MarketDataError("network disabled in test")


def make_workflow():
    return ChatWorkflow(
        finance_qa=FinanceQAAgent(llm=FakeLLM()),
        tax_education=TaxEducationAgent(llm=FakeLLM()),
        market_analysis=MarketAnalysisAgent(llm=FakeLLM(), market_data=FakeMarket()),
        news_synthesizer=NewsSynthesizerAgent(llm=FakeLLM(), market_data=FakeMarket()),
    )


def test_general_question_routes_to_finance_qa():
    response = make_workflow().run("What is diversification?")
    assert response.agent == "Finance Q&A Agent"


def test_tax_question_routes_to_tax_education():
    response = make_workflow().run("How is a Roth IRA taxed?")
    assert response.agent == "Tax Education Agent"


def test_ticker_price_question_routes_to_market_analysis():
    response = make_workflow().run("What is the price of $AAPL today?")
    assert response.agent == "Market Analysis Agent"
    assert "AAPL" in response.text


def test_news_question_routes_to_news_synthesizer():
    response = make_workflow().run("Any recent news on $TSLA?")
    assert response.agent == "News Synthesizer Agent"
    assert "TSLA" in response.text


def test_market_question_without_ticker_falls_back_to_finance_qa():
    response = make_workflow().run("What is the current stock price?")
    assert response.agent == "Finance Q&A Agent"
