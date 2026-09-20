"""Rule-based intent classification and ticker extraction for the chat
router. Deterministic and dependency-free so it's fully unit-testable
without an LLM call."""
from __future__ import annotations

import re

INTENTS = (
    "market_analysis",
    "news_synthesizer",
    "tax_education",
    "finance_qa",
)

_KEYWORDS = {
    "market_analysis": [
        "price", "quote", "stock price", "trading at", "market cap",
        "how is", "day range", "52-week", "performing",
    ],
    "news_synthesizer": [
        "news", "headline", "announcement", "recent news", "what's happening",
        "reported", "press release",
    ],
    "tax_education": [
        "tax", "capital gains", "roth", "traditional ira", "401k", "401(k)",
        "wash sale", "tax-loss", "irs", "deduction",
    ],
}

_CASHTAG_RE = re.compile(r"\$([A-Za-z]{1,5})\b")
_BARE_TICKER_RE = re.compile(r"\b([A-Z]{1,5})\b")
_NOT_TICKERS = {
    "I", "A", "ETF", "ETFS", "IRA", "CEO", "CFO", "USA", "AI", "API", "ROI",
    "GDP", "FAQ", "ATM", "IPO", "SEC", "FDIC", "NYSE", "P", "E", "PE",
}


def classify_intent(query: str) -> str:
    """Scores the query against keyword lists per intent; returns the
    highest-scoring intent, defaulting to finance_qa for general questions."""
    lowered = query.lower()
    scores = {
        intent: sum(1 for kw in keywords if kw in lowered)
        for intent, keywords in _KEYWORDS.items()
    }
    best_intent, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score == 0:
        return "finance_qa"
    return best_intent


def extract_ticker(query: str) -> str | None:
    """Looks for a $CASHTAG first, then a bare all-caps 1-5 letter token
    that isn't a common acronym."""
    cashtag = _CASHTAG_RE.search(query)
    if cashtag:
        return cashtag.group(1).upper()

    for match in _BARE_TICKER_RE.finditer(query):
        token = match.group(1)
        if token not in _NOT_TICKERS:
            return token
    return None
