"""Smoke tests for the Streamlit app using Streamlit's AppTest harness -
runs the real app script headlessly and checks it renders without
exceptions, including with no GOOGLE_API_KEY configured."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "web_app" / "app.py")


def test_app_loads_without_exceptions(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)

    assert not at.exception
    assert any("Financial_Agent" in t.value for t in at.title)


def test_sidebar_shows_missing_api_key_warning(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)

    assert not at.exception
    warnings = [w.value for w in at.sidebar.warning]
    assert any("GOOGLE_API_KEY" in w for w in warnings)
