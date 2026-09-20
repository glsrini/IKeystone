# Financial_Agent

An AI Finance Assistant that helps beginners learn about investing through
a multi-agent conversational system: general Q&A grounded in a curated
knowledge base, live market data, portfolio analysis, and goal planning.

> **Educational only.** Financial_Agent does not provide personalized
> financial, investment, or tax advice. See the disclaimer in the app and
> in `config.yaml`.

## Architecture overview

```
User Query --> Workflow Router --> Agent --> RAG / Market Data --> LLM --> Response
```

**Six specialized agents:**

| Agent | Role | Backed by |
|---|---|---|
| Finance Q&A Agent | General financial education | RAG (FAISS) + Gemini |
| Tax Education Agent | Tax concepts and account types | RAG (FAISS) + Gemini |
| Market Analysis Agent | Real-time quote + trend narration | yfinance + Gemini |
| News Synthesizer Agent | Recent headlines, summarized | yfinance news + Gemini |
| Portfolio Analysis Agent | Holdings valuation, allocation, diversification | yfinance + Gemini |
| Goal Planning Agent | Contribution/projection math for a goal | Gemini |

**LangGraph workflow (`src/workflow/graph.py`):** the Chat tab routes free
text through a `StateGraph` - a rule-based router (`src/workflow/router.py`)
classifies intent and extracts a `$TICKER`, then a conditional edge sends
the query to one of four query-driven agents (Finance Q&A, Tax Education,
Market Analysis, News Synthesizer).

**Design decision:** Portfolio Analysis and Goal Planning take *structured*
inputs (a holdings table; a target amount/timeline/risk profile) rather than
free text, so the Streamlit app calls those two agents directly from their
own tabs instead of routing them through the chat graph. All six agents are
implemented and used; only four sit behind the chat router.

**RAG:** 18 curated financial-education articles (`src/data/knowledge_base/`)
are chunked and indexed into a local FAISS store (`src/rag/vector_store.py`),
built lazily on first use and cached to disk. Every answer that draws on it
cites the source article titles.

**Market data:** `src/utils/market_data.py` wraps `yfinance` (no API key
required) with a TTL cache and typed error handling for unknown tickers,
rate limits, and provider failures.

## Project structure

```
Financial_Agent/
├── src/
│   ├── agents/       # the six specialized agents
│   ├── core/         # config loading, LLM/embeddings wrappers
│   ├── data/          # curated knowledge base articles
│   ├── rag/           # FAISS chunking/indexing/retrieval
│   ├── web_app/       # Streamlit app + chart builders
│   ├── utils/          # market data, portfolio & goal math
│   └── workflow/      # LangGraph router + graph
├── tests/
├── config.yaml
├── requirements.txt
└── .env.example
```

## Setup

1. **Install dependencies** (Python 3.11+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Add your Gemini API key:**
   ```bash
   cp .env.example .env
   # edit .env and set GOOGLE_API_KEY=...
   ```
   Get a key at [Google AI Studio](https://aistudio.google.com/). Without a
   key, the app still runs: computed numbers (quotes, portfolio metrics,
   goal projections) work, but the conversational narration and RAG-grounded
   Q&A show a clear "unavailable without an API key" message instead of
   crashing.
3. **Run the app** (from the `Financial_Agent/` directory):
   ```bash
   streamlit run src/web_app/app.py
   ```

## Usage

- **Chat tab:** ask a general question ("What is dollar-cost averaging?"),
  or mention a ticker for market/news questions ("How is $AAPL doing
  today?"). Answers grounded in the knowledge base show their sources.
- **Portfolio tab:** enter holdings (ticker, shares, cost basis) in the
  editable table and click **Analyze Portfolio** for a valuation, allocation
  chart, and diversification score.
- **Market tab:** enter a ticker and click **Get Quote** for price, recent
  history, and recent news.
- **Goals tab:** set a target amount, timeline, and risk tolerance; either
  solve for the required monthly contribution or project a balance from a
  fixed one.

## Testing

```bash
python3 -m pytest tests/ -v --cov=src --cov-report=term-missing
```

45 tests, ~78% overall statement coverage. The math and orchestration
modules that don't require live API calls are close to fully covered
(`utils/portfolio.py` 100%, `workflow/graph.py` and `workflow/router.py`
100%, `utils/goal_planning.py` 93%, `utils/market_data.py` 92%); the
agents are tested with injected fake LLMs/market clients so their control
flow is verified without a real API key. `src/web_app/app.py` and
`charts.py` are covered by a Streamlit `AppTest` smoke test plus manual
browser verification (see Troubleshooting) rather than exhaustive unit
tests, since most of their code is Streamlit widget wiring.

## Troubleshooting

- **"GOOGLE_API_KEY is not set"** - copy `.env.example` to `.env` and add a
  key; conversational features are disabled without one, but the rest of
  the app still works (see Setup, step 2).
- **Market/news data fails to load** - `src/utils/market_data.py` needs
  normal outbound internet access to reach Yahoo Finance via `yfinance`.
  This was built and verified in a sandboxed CI-like environment whose
  egress policy blocks those hosts (confirmed via `yfinance`'s own error
  output, not a code bug); it was validated instead with mocked `yfinance`
  calls in `tests/test_market_data.py`, and the Streamlit app was verified
  to degrade to a clear in-app error message rather than crash when that
  happens. It works normally with standard internet access.
- **FAISS index rebuilds are slow** - the first RAG query after startup
  builds and caches the index under `src/data/faiss_index/` (gitignored);
  subsequent runs load it from disk.
- **Rate limits / API errors from Gemini** - agents surface the provider's
  error message directly; retry after a pause, or check your API quota.

## Future directions

Voice interface, mobile app, Monte Carlo risk modeling, brokerage API
integration, MCP server for Claude Desktop, and the other enhancements are
tracked as follow-ups - see the original problem statement for the full
list. This MVP focuses on the core six-agent conversational experience.
