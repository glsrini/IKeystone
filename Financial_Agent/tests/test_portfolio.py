import pytest

from src.utils.portfolio import Holding, analyze_portfolio


def price_lookup_factory(prices: dict[str, float]):
    def get_price(ticker: str) -> float:
        return prices[ticker]

    return get_price


def test_analyze_portfolio_computes_value_and_gain_loss():
    holdings = [
        Holding(ticker="AAPL", shares=10, cost_basis=1500.0),
        Holding(ticker="BND", shares=20, cost_basis=1600.0),
    ]
    get_price = price_lookup_factory({"AAPL": 180.0, "BND": 75.0})

    summary = analyze_portfolio(holdings, get_price)

    assert summary.total_market_value == pytest.approx(10 * 180.0 + 20 * 75.0)
    aapl = next(h for h in summary.holdings if h.ticker == "AAPL")
    assert aapl.market_value == pytest.approx(1800.0)
    assert aapl.gain_loss == pytest.approx(300.0)
    assert aapl.gain_loss_pct == pytest.approx(20.0)


def test_weights_sum_to_one():
    holdings = [
        Holding(ticker="A", shares=1, cost_basis=100),
        Holding(ticker="B", shares=1, cost_basis=100),
        Holding(ticker="C", shares=1, cost_basis=100),
    ]
    get_price = price_lookup_factory({"A": 100, "B": 200, "C": 300})

    summary = analyze_portfolio(holdings, get_price)

    assert sum(h.weight for h in summary.holdings) == pytest.approx(1.0)


def test_diversification_score_is_higher_for_even_allocation():
    even_holdings = [Holding(ticker=t, shares=1, cost_basis=100) for t in "ABCD"]
    even_prices = price_lookup_factory({"A": 100, "B": 100, "C": 100, "D": 100})
    even_summary = analyze_portfolio(even_holdings, even_prices)

    concentrated_holdings = [Holding(ticker=t, shares=1, cost_basis=100) for t in "ABCD"]
    concentrated_prices = price_lookup_factory({"A": 970, "B": 10, "C": 10, "D": 10})
    concentrated_summary = analyze_portfolio(concentrated_holdings, concentrated_prices)

    assert even_summary.diversification_score > concentrated_summary.diversification_score
    assert even_summary.diversification_score == pytest.approx(1.0, abs=1e-6)


def test_single_holding_is_not_diversified():
    holdings = [Holding(ticker="AAPL", shares=1, cost_basis=100)]
    get_price = price_lookup_factory({"AAPL": 150})

    summary = analyze_portfolio(holdings, get_price)

    assert summary.diversification_score == 0.0


def test_empty_portfolio_raises():
    with pytest.raises(ValueError):
        analyze_portfolio([], price_lookup_factory({}))
