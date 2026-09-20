"""LangGraph orchestration for the chat surface: routes a free-text query to
one of the query-driven agents (Finance Q&A, Market Analysis, News
Synthesizer, Tax Education).

Portfolio Analysis and Goal Planning take structured inputs (a list of
holdings; a target/timeline/risk profile) rather than free text, so the
Streamlit app calls those two agents directly from their dedicated tabs
instead of through this router - see README "Design decisions".
"""
from __future__ import annotations

from typing import TypedDict

from src.agents.base import AgentResponse
from src.agents.finance_qa_agent import FinanceQAAgent
from src.agents.market_analysis_agent import MarketAnalysisAgent
from src.agents.news_synthesizer_agent import NewsSynthesizerAgent
from src.agents.tax_education_agent import TaxEducationAgent
from src.workflow.router import classify_intent, extract_ticker

TICKER_INTENTS = {"market_analysis", "news_synthesizer"}


class ChatState(TypedDict, total=False):
    query: str
    intent: str
    ticker: str | None
    response: AgentResponse


class ChatWorkflow:
    def __init__(
        self,
        finance_qa: FinanceQAAgent | None = None,
        market_analysis: MarketAnalysisAgent | None = None,
        news_synthesizer: NewsSynthesizerAgent | None = None,
        tax_education: TaxEducationAgent | None = None,
    ):
        self.agents = {
            "finance_qa": finance_qa or FinanceQAAgent(),
            "market_analysis": market_analysis or MarketAnalysisAgent(),
            "news_synthesizer": news_synthesizer or NewsSynthesizerAgent(),
            "tax_education": tax_education or TaxEducationAgent(),
        }
        self._graph = self._build_graph()

    def _route(self, state: ChatState) -> ChatState:
        intent = classify_intent(state["query"])
        ticker = extract_ticker(state["query"])
        if intent in TICKER_INTENTS and not ticker:
            # Can't act on a ticker-dependent intent without a ticker -
            # fall back to general education instead of failing.
            intent = "finance_qa"
        return {**state, "intent": intent, "ticker": ticker}

    def _select_intent(self, state: ChatState) -> str:
        return state["intent"]

    def _run_finance_qa(self, state: ChatState) -> ChatState:
        response = self.agents["finance_qa"].respond(state["query"])
        return {**state, "response": response}

    def _run_tax_education(self, state: ChatState) -> ChatState:
        response = self.agents["tax_education"].respond(state["query"])
        return {**state, "response": response}

    def _run_market_analysis(self, state: ChatState) -> ChatState:
        response = self.agents["market_analysis"].respond(
            state["ticker"], user_question=state["query"]
        )
        return {**state, "response": response}

    def _run_news_synthesizer(self, state: ChatState) -> ChatState:
        response = self.agents["news_synthesizer"].respond(state["ticker"])
        return {**state, "response": response}

    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        graph = StateGraph(ChatState)
        graph.add_node("router", self._route)
        graph.add_node("finance_qa", self._run_finance_qa)
        graph.add_node("tax_education", self._run_tax_education)
        graph.add_node("market_analysis", self._run_market_analysis)
        graph.add_node("news_synthesizer", self._run_news_synthesizer)

        graph.set_entry_point("router")
        graph.add_conditional_edges(
            "router",
            self._select_intent,
            {
                "finance_qa": "finance_qa",
                "tax_education": "tax_education",
                "market_analysis": "market_analysis",
                "news_synthesizer": "news_synthesizer",
            },
        )
        for node in ("finance_qa", "tax_education", "market_analysis", "news_synthesizer"):
            graph.add_edge(node, END)

        return graph.compile()

    def run(self, query: str) -> AgentResponse:
        result = self._graph.invoke({"query": query})
        return result["response"]
