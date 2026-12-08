"""Offline tests for the yfinance MCP data layer (fake tickers, no network).

The live check is opt-in:  YF_LIVE=1 pytest tests/test_yfinance_mcp.py
"""
import asyncio
import math
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from forecaster.yfinance_mcp import data

NOW = datetime.now(timezone.utc)


class FakeFunds:
    top_holdings = pd.DataFrame({"Name": ["Tesla Inc", "Roku"], "Holding Percent": [0.13, 0.05]},
                                index=pd.Index(["TSLA", "ROKU"], name="Symbol"))
    sector_weightings = {"technology": 0.4, "healthcare": float("nan")}


class FakeTicker:
    def __init__(self, symbol):
        self.ticker = symbol
        self.info = {"shortName": f"{symbol} Inc", "quoteType": "EQUITY", "currentPrice": 100.0,
                     "trailingPE": 20.5, "forwardPE": 18.0, "beta": float("nan"), "sector": "Technology",
                     "targetMedianPrice": 120.0, "recommendationKey": "buy"}
        self.institutional_holders = pd.DataFrame({
            "Date Reported": [pd.Timestamp("2026-09-30")] * 2,
            "Holder": ["Vanguard Group Inc", "Berkshire Hathaway, Inc" if symbol == "AAPL" else "BlackRock Inc."],
            "pctHeld": [0.08, 0.015], "Shares": [1000, 500], "Value": [1e5, 5e4], "pctChange": [0.01, 0.0]})
        self.mutualfund_holders = pd.DataFrame()
        self.major_holders = pd.DataFrame({"Value": [0.02, 0.66]},
                                          index=pd.Index(["insidersPercentHeld", "institutionsPercentHeld"], name="Breakdown"))
        recent, old = (NOW - timedelta(days=5)).date(), (NOW - timedelta(days=200)).date()
        self.insider_transactions = pd.DataFrame({
            "Shares": [100, 200, 300, 50, 10], "Value": [1e4, 2e4, 3e4, 0, 1e3], "URL": [""] * 5,
            "Text": ["Purchase at price 100", "Purchase at price 101", "Purchase at price 99",
                     "Stock Award(Grant) at price 0.00", "Sale at price 150"],
            "Insider": ["A", "B", "MUSK ELON", "A", "OLD SELLER"],
            "Position": ["CEO", "CFO", "Director", "CEO", "Director"],
            "Transaction": [""] * 5,
            "Start Date": [pd.Timestamp(recent)] * 4 + [pd.Timestamp(old)],
            "Ownership": ["D"] * 5})
        self.upgrades_downgrades = pd.DataFrame(
            {"Firm": ["Big Bank", "Old Firm"], "ToGrade": ["Buy", "Hold"], "FromGrade": ["Hold", "Sell"],
             "Action": ["up", "up"]},
            index=pd.DatetimeIndex([NOW - timedelta(days=3), NOW - timedelta(days=400)], name="GradeDate"))
        self.news = [
            {"content": {"title": "Fresh story", "pubDate": (NOW - timedelta(days=1)).isoformat().replace("+00:00", "Z"),
                         "provider": {"displayName": "Wire"}, "canonicalUrl": {"url": "https://example.com/a"}}},
            {"content": {"title": "Stale story", "pubDate": (NOW - timedelta(days=30)).isoformat(),
                         "provider": {"displayName": "Wire"}, "canonicalUrl": {"url": "https://example.com/b"}}},
        ]
        self.calendar = {"Earnings Date": [NOW.date()], "Earnings Average": 1.2}
        self.earnings_dates = pd.DataFrame({"EPS Estimate": [1.0], "Reported EPS": [1.1], "Surprise(%)": [10.0]},
                                           index=pd.DatetimeIndex([pd.Timestamp("2026-10-30")], name="Earnings Date"))
        self.funds_data = FakeFunds()

    def history(self, period, interval, auto_adjust):
        idx = pd.date_range("2026-12-01", periods=3, freq="D", name="Date")
        return pd.DataFrame({"Open": [1, 2, 3], "High": [1, 2, 3], "Low": [1, 2, 3],
                             "Close": [100.0, 102.0, 110.0], "Volume": [10, 20, 30]}, index=idx)


class EmptyTicker:
    ticker = "NOPE"
    info = {"trailingPegRatio": None}


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    data._CACHE.clear()
    monkeypatch.setattr(data, "ticker_factory", lambda s: EmptyTicker() if s == "NOPE" else FakeTicker(s))
    yield
    data._CACHE.clear()


def test_symbol_validation():
    assert data.check_symbol(" brk-b ") == "BRK-B"
    assert data.check_symbol("^GSPC") == "^GSPC"
    for bad in ["", "bad symbol", "a;rm", "X" * 20]:
        with pytest.raises(ValueError):
            data.check_symbol(bad)


def test_clean_handles_pandas_values():
    assert data.clean(float("nan")) is None
    assert data.clean(pd.Timestamp("2026-01-02")) == "2026-01-02T00:00:00"
    assert data.clean(pd.NaT) is None
    import numpy as np
    assert data.clean(np.int64(5)) == 5 and data.clean({"a": [np.float64(1.5)]}) == {"a": [1.5]}


def test_quote_and_unknown_symbol():
    q = data.quote("aapl")
    assert q["symbol"] == "AAPL" and q["quote"]["currentPrice"] == 100.0 and q["quote"]["beta"] is None
    assert "Yahoo" in q["source"]
    with pytest.raises(ValueError, match="check the ticker"):
        data.quote("NOPE")


def test_etf_price_fallback(monkeypatch):
    etf = FakeTicker("SPY")
    etf.info = {"shortName": "SPDR S&P 500", "quoteType": "ETF", "regularMarketPrice": 680.5}
    monkeypatch.setattr(data, "ticker_factory", lambda s: etf)
    assert data.quote("SPY")["quote"]["currentPrice"] == 680.5


def test_metrics_suggestions():
    m = data.metrics("AAPL", ["trailingPE", "peRatio"])
    assert m["metrics"] == {"trailingPE": 20.5} and m["missing"] == ["peRatio"]
    assert "trailingPE" in m["suggestions"]["peRatio"]
    assert "currentPrice" in data.metrics("AAPL")["available_metrics"]


def test_price_history():
    h = data.price_history("SPY", "5d")
    assert h["change_pct"] == 10.0 and len(h["bars"]) == 3 and set(h["bars"][0]) >= {"date", "close", "volume"}
    with pytest.raises(ValueError):
        data.price_history("SPY", "7d")
    with pytest.raises(ValueError):
        data.price_history("SPY", "1mo", "2h")


def test_holders_and_reverse_lookup():
    h = data.holders("AAPL")
    assert h["breakdown"]["institutionsPercentHeld"] == 0.66
    assert h["institutions"][0]["Date Reported"].startswith("2026-09-30")
    r = data.find_fund_positions("berkshire", ["AAPL", "MSFT", "NOPE!"])
    assert [p["symbol"] for p in r["positions"]] == ["AAPL"]
    assert "NOPE!" in r["errors"]
    with pytest.raises(ValueError):
        data.find_fund_positions("ab", ["AAPL"])
    with pytest.raises(ValueError):
        data.find_fund_positions("Berkshire", ["AAPL"] * 61)


def test_insider_trades():
    t = data.insider_trades("TSLA", days=90)
    assert [x["type"] for x in t["trades"]] == ["buy", "buy", "buy", "award"]  # old sale filtered out
    assert t["open_market_buys"] == 3 and t["cluster_buying"] is True  # A, B and MUSK: 3 distinct buyers
    musk = data.insider_trades("TSLA", days=90, insider="musk")
    assert len(musk["trades"]) == 1 and musk["trades"][0]["insider"] == "MUSK ELON"


def test_no_cluster_with_one_buyer():
    t = data.insider_trades("TSLA", days=90, insider="A")
    assert t["open_market_buys"] == 1 and t["cluster_buying"] is False


def test_analyst_news_earnings_funds():
    a = data.analyst_view("IONQ")
    assert a["targets"]["targetMedianPrice"] == 120.0 and [c["Firm"] for c in a["rating_changes"]] == ["Big Bank"]
    n = data.news("NVDA", days=14)
    assert [x["title"] for x in n["articles"]] == ["Fresh story"] and n["articles"][0]["url"].startswith("https://")
    e = data.earnings("NVDA")
    assert e["recent_and_scheduled"][0]["Surprise(%)"] == 10.0 and e["upcoming"]["Earnings Average"] == 1.2
    f = data.fund_holdings("ARKK")
    assert f["top_holdings"][0]["symbol"] == "TSLA" and f["sector_weights"]["healthcare"] is None


def test_server_registers_read_only_tools():
    from forecaster.yfinance_mcp.server import app
    tools = asyncio.run(app.list_tools())
    names = {t.name for t in tools}
    assert len(names) == 11 and "find_fund_positions" in names
    assert all(t.annotations.read_only_hint for t in tools)
    assert not any(w in n for n in names for w in ("order", "buy", "sell", "trade_place"))


@pytest.mark.skipif(not os.environ.get("YF_LIVE"), reason="set YF_LIVE=1 to hit Yahoo Finance")
def test_live_smoke(monkeypatch):
    monkeypatch.setattr(data, "ticker_factory", data._default_factory)
    q = data.quote("SPY")  # an ETF: exercises the price fallback
    assert q["quote"]["currentPrice"] and not math.isnan(q["quote"]["currentPrice"])
