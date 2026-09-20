from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.utils.market_data import MarketDataClient, MarketDataError


def make_fake_ticker(**fast_info_overrides):
    fast_info = {
        "last_price": 150.0,
        "previous_close": 148.0,
        "day_high": 151.5,
        "day_low": 147.25,
        "market_cap": 2_500_000_000,
        "currency": "USD",
    }
    fast_info.update(fast_info_overrides)
    fake = MagicMock()
    fake.fast_info = fast_info
    return fake


def test_get_quote_computes_change_and_pct():
    client = MarketDataClient(cache_ttl_seconds=60)
    with patch("yfinance.Ticker", return_value=make_fake_ticker()):
        quote = client.get_quote("aapl")

    assert quote["ticker"] == "AAPL"
    assert quote["price"] == 150.0
    assert quote["change"] == pytest.approx(2.0)
    assert quote["change_pct"] == pytest.approx(2 / 148 * 100, rel=1e-3)


def test_get_quote_is_cached_within_ttl():
    client = MarketDataClient(cache_ttl_seconds=60)
    with patch("yfinance.Ticker", return_value=make_fake_ticker()) as mock_cls:
        client.get_quote("AAPL")
        client.get_quote("AAPL")

    assert mock_cls.call_count == 1


def test_get_quote_raises_marketdataerror_on_missing_price():
    client = MarketDataClient(cache_ttl_seconds=60)
    with patch("yfinance.Ticker", return_value=make_fake_ticker(last_price=None)):
        with pytest.raises(MarketDataError):
            client.get_quote("BADTICKER")


def test_get_quote_wraps_provider_exceptions():
    client = MarketDataClient(cache_ttl_seconds=60)
    broken = MagicMock()
    type(broken).fast_info = property(lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    with patch("yfinance.Ticker", return_value=broken):
        with pytest.raises(MarketDataError):
            client.get_quote("AAPL")


def test_get_history_raises_on_empty_dataframe():
    client = MarketDataClient(cache_ttl_seconds=60)
    fake = MagicMock()
    fake.history.return_value = pd.DataFrame()
    with patch("yfinance.Ticker", return_value=fake):
        with pytest.raises(MarketDataError):
            client.get_history("BADTICKER")


def test_get_history_returns_dataframe():
    client = MarketDataClient(cache_ttl_seconds=60)
    fake = MagicMock()
    fake.history.return_value = pd.DataFrame({"Close": [1.0, 2.0, 3.0]})
    with patch("yfinance.Ticker", return_value=fake):
        hist = client.get_history("AAPL", period="5d")

    assert list(hist["Close"]) == [1.0, 2.0, 3.0]


def test_get_news_returns_parsed_articles():
    client = MarketDataClient(cache_ttl_seconds=60)
    fake = MagicMock()
    fake.news = [
        {
            "content": {
                "title": "Company beats earnings",
                "provider": {"displayName": "Reuters"},
                "canonicalUrl": {"url": "https://example.com/a"},
                "pubDate": "2026-01-01",
            }
        }
    ]
    with patch("yfinance.Ticker", return_value=fake):
        articles = client.get_news("AAPL", limit=5)

    assert len(articles) == 1
    assert articles[0]["title"] == "Company beats earnings"
    assert articles[0]["publisher"] == "Reuters"


def test_get_news_wraps_provider_exceptions():
    client = MarketDataClient(cache_ttl_seconds=60)
    fake = MagicMock()
    type(fake).news = property(lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    with patch("yfinance.Ticker", return_value=fake):
        with pytest.raises(MarketDataError):
            client.get_news("AAPL")
