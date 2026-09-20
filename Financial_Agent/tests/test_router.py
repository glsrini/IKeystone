from src.workflow.router import classify_intent, extract_ticker


def test_classify_intent_market():
    assert classify_intent("What is the current price of AAPL?") == "market_analysis"


def test_classify_intent_news():
    assert classify_intent("Any recent news on Tesla?") == "news_synthesizer"


def test_classify_intent_tax():
    assert classify_intent("How does a Roth IRA get taxed?") == "tax_education"


def test_classify_intent_default_finance_qa():
    assert classify_intent("What is diversification?") == "finance_qa"


def test_extract_ticker_cashtag():
    assert extract_ticker("How is $AAPL doing today?") == "AAPL"


def test_extract_ticker_bare_uppercase():
    assert extract_ticker("What is the price of TSLA?") == "TSLA"


def test_extract_ticker_ignores_common_acronyms():
    assert extract_ticker("Should I open an IRA or a 401K?") is None


def test_extract_ticker_none_found():
    assert extract_ticker("what is compound interest?") is None
