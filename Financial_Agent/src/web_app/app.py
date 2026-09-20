"""Financial_Agent - Streamlit entry point.

Run from the project root:
    streamlit run src/web_app/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.agents.finance_qa_agent import FinanceQAAgent
from src.agents.goal_planning_agent import GoalPlanningAgent
from src.agents.market_analysis_agent import MarketAnalysisAgent
from src.agents.news_synthesizer_agent import NewsSynthesizerAgent
from src.agents.portfolio_analysis_agent import PortfolioAnalysisAgent
from src.agents.tax_education_agent import TaxEducationAgent
from src.core.config import get_settings
from src.core.llm import MissingApiKeyError
from src.rag.vector_store import KnowledgeBase
from src.utils.goal_planning import RISK_PROFILES
from src.utils.market_data import MarketDataClient, MarketDataError
from src.utils.portfolio import Holding
from src.web_app.charts import allocation_donut, goal_projection_line, price_history_line
from src.workflow.graph import ChatWorkflow

settings = get_settings()
st.set_page_config(page_title=settings.app_title, page_icon="\U0001F4C8", layout="wide")


@st.cache_resource
def get_market_client() -> MarketDataClient:
    return MarketDataClient()


@st.cache_resource
def get_knowledge_base() -> KnowledgeBase:
    from src.core.llm import get_embeddings

    return KnowledgeBase(embeddings=get_embeddings())


@st.cache_resource
def get_workflow() -> ChatWorkflow:
    kb = get_knowledge_base()
    market = get_market_client()
    return ChatWorkflow(
        finance_qa=FinanceQAAgent(knowledge_base=kb),
        tax_education=TaxEducationAgent(knowledge_base=kb),
        market_analysis=MarketAnalysisAgent(market_data=market),
        news_synthesizer=NewsSynthesizerAgent(market_data=market),
    )


@st.cache_resource
def get_portfolio_agent() -> PortfolioAnalysisAgent:
    return PortfolioAnalysisAgent(market_data=get_market_client())


@st.cache_resource
def get_goal_agent() -> GoalPlanningAgent:
    return GoalPlanningAgent()


def render_sidebar():
    st.sidebar.title(settings.app_title)
    st.sidebar.caption("Democratizing financial literacy through AI")
    st.sidebar.info(settings.disclaimer)
    if not settings.google_api_key:
        st.sidebar.warning(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
            "Gemini API key to enable the conversational agents."
        )


def render_chat_tab():
    st.subheader("Ask a financial question")
    st.caption(
        "Routes to the Finance Q&A, Market Analysis, News Synthesizer, or Tax "
        "Education agent depending on your question. Mention a ticker like "
        "$AAPL for market/news questions."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for entry in st.session_state.chat_history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["text"])
            if entry.get("agent"):
                st.caption(f"Answered by: {entry['agent']}")
            if entry.get("citations"):
                sources = ", ".join(sorted({c.title for c in entry["citations"]}))
                st.caption(f"Sources: {sources}")

    query = st.chat_input("e.g. What is dollar-cost averaging?")
    if query:
        st.session_state.chat_history.append({"role": "user", "text": query})
        with st.chat_message("user"):
            st.markdown(query)
        with st.chat_message("assistant"):
            try:
                response = get_workflow().run(query)
                st.markdown(response.text)
                if response.citations:
                    sources = ", ".join(sorted({c.title for c in response.citations}))
                    st.caption(f"Sources: {sources}")
                st.caption(f"Answered by: {response.agent}")
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "text": response.text,
                        "agent": response.agent,
                        "citations": response.citations,
                    }
                )
            except MissingApiKeyError as exc:
                st.error(str(exc))


def render_portfolio_tab():
    st.subheader("Portfolio analysis")
    st.caption("Enter your holdings, then analyze for allocation and diversification.")

    default_rows = pd.DataFrame(
        [
            {"Ticker": "AAPL", "Shares": 10.0, "Cost Basis ($)": 1500.0},
            {"Ticker": "BND", "Shares": 20.0, "Cost Basis ($)": 1600.0},
        ]
    )
    edited = st.data_editor(default_rows, num_rows="dynamic", use_container_width=True)

    if st.button("Analyze Portfolio", type="primary"):
        holdings = [
            Holding(
                ticker=str(row["Ticker"]).strip().upper(),
                shares=float(row["Shares"]),
                cost_basis=float(row["Cost Basis ($)"]),
            )
            for _, row in edited.iterrows()
            if str(row["Ticker"]).strip()
        ]
        if not holdings:
            st.warning("Add at least one holding.")
            return

        agent = get_portfolio_agent()
        try:
            response = agent.respond(holdings)
        except MarketDataError as exc:
            st.error(str(exc))
            return

        if response.data is None:
            st.error(response.text)
            return

        summary = response.data["summary"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Value", f"${summary.total_market_value:,.2f}")
        col2.metric(
            "Total Gain/Loss",
            f"${summary.total_gain_loss:,.2f}",
            f"{summary.total_gain_loss_pct:+.1f}%",
        )
        col3.metric("Diversification Score", f"{summary.diversification_score:.2f} / 1.00")

        chart_col, table_col = st.columns([1, 1])
        with chart_col:
            fig = allocation_donut(
                [h.ticker for h in summary.holdings],
                [h.market_value for h in summary.holdings],
            )
            st.plotly_chart(fig, use_container_width=True)
        with table_col:
            table = pd.DataFrame(
                [
                    {
                        "Ticker": h.ticker,
                        "Shares": h.shares,
                        "Price": h.current_price,
                        "Value": h.market_value,
                        "Weight %": h.weight * 100,
                        "Gain/Loss %": h.gain_loss_pct,
                    }
                    for h in summary.holdings
                ]
            )
            st.dataframe(table, use_container_width=True, hide_index=True)

        st.markdown("#### Insights")
        st.markdown(response.text)


def render_market_tab():
    st.subheader("Market overview")
    ticker = st.text_input("Ticker", value="AAPL").strip().upper()

    if st.button("Get Quote", type="primary") and ticker:
        market = get_market_client()
        try:
            quote = market.get_quote(ticker)
        except MarketDataError as exc:
            st.error(str(exc))
            return

        col1, col2, col3 = st.columns(3)
        col1.metric(
            f"{quote['ticker']} Price",
            f"${quote['price']:.2f}",
            f"{quote['change_pct']:+.2f}%" if quote["change_pct"] is not None else None,
        )
        col2.metric("Day Range", f"${quote['day_low']:.2f} - ${quote['day_high']:.2f}"
                    if quote["day_low"] and quote["day_high"] else "N/A")
        col3.metric("Market Cap", f"${quote['market_cap']:,}" if quote["market_cap"] else "N/A")

        try:
            hist = market.get_history(ticker)
            fig = price_history_line(hist.index, hist["Close"], ticker)
            st.plotly_chart(fig, use_container_width=True)
        except MarketDataError as exc:
            st.warning(f"Price history unavailable: {exc}")

        try:
            analysis_agent = MarketAnalysisAgent(market_data=market)
            insight = analysis_agent.respond(ticker)
            st.markdown("#### Analysis")
            st.markdown(insight.text)
        except MissingApiKeyError as exc:
            st.info(str(exc))

        st.markdown("#### Recent news")
        try:
            news_agent = NewsSynthesizerAgent(market_data=market)
            news = news_agent.respond(ticker)
            st.markdown(news.text)
            for article in (news.data or {}).get("articles", []):
                st.caption(f"- [{article['title']}]({article['link']}) - {article['publisher']}")
        except MissingApiKeyError as exc:
            st.info(str(exc))


def render_goals_tab():
    st.subheader("Financial goal planning")

    col1, col2 = st.columns(2)
    with col1:
        target_amount = st.number_input("Target amount ($)", min_value=0.0, value=50000.0, step=1000.0)
        years = st.number_input("Years to reach goal", min_value=0.5, value=10.0, step=0.5)
        initial_amount = st.number_input("Starting amount ($)", min_value=0.0, value=0.0, step=500.0)
    with col2:
        risk_tolerance = st.selectbox("Risk tolerance", RISK_PROFILES, index=1)
        solve_mode = st.radio(
            "I want to...",
            ["Find the monthly contribution needed", "Project a balance from a fixed contribution"],
        )
        monthly_contribution = None
        if solve_mode.startswith("Project"):
            monthly_contribution = st.number_input(
                "Monthly contribution ($)", min_value=0.0, value=300.0, step=50.0
            )

    if st.button("Plan my goal", type="primary"):
        agent = get_goal_agent()
        response = agent.respond(
            target_amount=target_amount,
            years=years,
            initial_amount=initial_amount,
            monthly_contribution=monthly_contribution,
            risk_tolerance=risk_tolerance,
        )
        data = response.data
        col1, col2 = st.columns(2)
        col1.metric("Monthly contribution used", f"${data['monthly_contribution']:,.2f}")
        col2.metric("Projected final balance", f"${data['projection'].final_balance:,.2f}")

        fig = goal_projection_line(
            data["projection"].months, data["projection"].balances, target_amount
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Guidance")
        st.markdown(response.text)


def main():
    render_sidebar()
    st.title(settings.app_title)
    tabs = st.tabs(["Chat", "Portfolio", "Market", "Goals"])
    with tabs[0]:
        render_chat_tab()
    with tabs[1]:
        render_portfolio_tab()
    with tabs[2]:
        render_market_tab()
    with tabs[3]:
        render_goals_tab()


if __name__ == "__main__":
    main()
