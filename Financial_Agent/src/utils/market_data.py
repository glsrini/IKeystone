"""yfinance wrapper: quotes, history, and news, with a small TTL cache and
graceful error handling for API failures / unknown tickers / rate limits.

No API key required - this module can be exercised live in tests.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.core.config import get_settings


class MarketDataError(RuntimeError):
    """Raised when a ticker can't be resolved or the data provider fails."""


@dataclass
class _TTLCache:
    ttl_seconds: int
    _store: dict[str, tuple[float, Any]] = field(default_factory=dict)

    def get(self, key: str):
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.time() > expires_at:
            del self._store[key]
            return None
        return value

    def set(self, key: str, value: Any):
        self._store[key] = (time.time() + self.ttl_seconds, value)

    def clear(self):
        self._store.clear()


class MarketDataClient:
    def __init__(self, cache_ttl_seconds: int | None = None):
        settings = get_settings()
        self._cache = _TTLCache(cache_ttl_seconds or settings.market_cache_ttl)
        self._default_period = settings.default_history_period
        self._news_limit = settings.news_limit

    def get_quote(self, ticker: str) -> dict:
        """Current price, day change, and basic company info for a ticker."""
        ticker = ticker.upper().strip()
        cache_key = f"quote:{ticker}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        import yfinance as yf

        try:
            t = yf.Ticker(ticker)
            info = t.fast_info
            price = info.get("last_price")
            prev_close = info.get("previous_close")
            if price is None:
                raise MarketDataError(f"No price data found for ticker '{ticker}'.")
            change = None
            change_pct = None
            if prev_close:
                change = price - prev_close
                change_pct = (change / prev_close) * 100

            quote = {
                "ticker": ticker,
                "price": round(price, 2),
                "previous_close": round(prev_close, 2) if prev_close else None,
                "change": round(change, 2) if change is not None else None,
                "change_pct": round(change_pct, 2) if change_pct is not None else None,
                "day_high": round(info.get("day_high"), 2) if info.get("day_high") else None,
                "day_low": round(info.get("day_low"), 2) if info.get("day_low") else None,
                "market_cap": info.get("market_cap"),
                "currency": info.get("currency"),
            }
        except MarketDataError:
            raise
        except Exception as exc:  # yfinance/network failures, unknown tickers, rate limits
            raise MarketDataError(f"Failed to fetch quote for '{ticker}': {exc}") from exc

        self._cache.set(cache_key, quote)
        return quote

    def get_history(self, ticker: str, period: str | None = None):
        """Returns a pandas DataFrame of historical OHLCV data."""
        ticker = ticker.upper().strip()
        period = period or self._default_period
        cache_key = f"history:{ticker}:{period}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        import yfinance as yf

        try:
            hist = yf.Ticker(ticker).history(period=period)
            if hist.empty:
                raise MarketDataError(f"No historical data found for ticker '{ticker}'.")
        except MarketDataError:
            raise
        except Exception as exc:
            raise MarketDataError(f"Failed to fetch history for '{ticker}': {exc}") from exc

        self._cache.set(cache_key, hist)
        return hist

    def get_news(self, ticker: str, limit: int | None = None) -> list[dict]:
        """Recent news headlines for a ticker via Yahoo Finance (no API key)."""
        ticker = ticker.upper().strip()
        limit = limit or self._news_limit
        cache_key = f"news:{ticker}:{limit}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        import yfinance as yf

        try:
            raw_news = yf.Ticker(ticker).news or []
        except Exception as exc:
            raise MarketDataError(f"Failed to fetch news for '{ticker}': {exc}") from exc

        articles = []
        for item in raw_news[:limit]:
            content = item.get("content", item)
            articles.append(
                {
                    "title": content.get("title", "Untitled"),
                    "publisher": (content.get("provider") or {}).get("displayName")
                    or item.get("publisher", "Unknown"),
                    "link": (content.get("canonicalUrl") or {}).get("url")
                    or item.get("link", ""),
                    "published": content.get("pubDate", item.get("providerPublishTime", "")),
                }
            )
        self._cache.set(cache_key, articles)
        return articles
