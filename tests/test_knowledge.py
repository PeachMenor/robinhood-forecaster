"""Offline tests for the knowledge layer: fake SEC responses, fake prices, fake news.

Live check (needs SEC_USER_AGENT in private/.env):  KNOWLEDGE_LIVE=1 pytest tests/test_knowledge.py
"""
import asyncio
import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from forecaster.knowledge import market, sec13f
from forecaster.knowledge.news import NewsStore, lexicon_tone

NS = 'xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable"'


def table(rows):
    body = "".join(
        f"<infoTable><nameOfIssuer>{n}</nameOfIssuer><titleOfClass>{c}</titleOfClass><cusip>{cu}</cusip>"
        f"<value>{v}</value><shrsOrPrnAmt><sshPrnamt>{s}</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>"
        + (f"<putCall>{pc}</putCall>" if pc else "") + "</infoTable>"
        for n, c, cu, v, s, pc in rows)
    return f"<informationTable {NS}>{body}</informationTable>".encode()


Q3 = table([("APPLE INC", "COM", "037833100", 600, 60, ""),
            ("APPLE INC", "COM", "037833100", 100, 10, ""),          # split row, merged
            ("ALPHABET INC", "CAP STK CL C", "02079K107", 200, 20, ""),
            ("HORTON D R INC", "COM", "23331A109", 50, 5, ""),
            ("NVIDIA CORP", "COM", "67066G104", 50, 5, "PUT")])
Q2 = table([("APPLE INC", "COM", "037833100", 500, 100, ""),
            ("ALPHABET INC", "CAP STK CL C", "02079K107", 100, 10, ""),
            ("KRAFT HEINZ CO", "COM", "500754106", 80, 8, "")])
FILES = {
    "https://data.sec.gov/submissions/CIK0001067983.json": json.dumps({"filings": {"recent": {
        "form": ["4", "13F-HR", "13F-HR/A", "13F-HR"],
        "accessionNumber": ["x", "0001-26-000002", "0001-26-000009", "0001-26-000001"],
        "filingDate": ["2026-12-01", "2026-11-14", "2026-11-20", "2026-08-14"],
        "reportDate": ["2026-11-30", "2026-09-30", "2026-06-30", "2026-06-30"]}}}).encode(),
    "https://www.sec.gov/Archives/edgar/data/1067983/000126000002/index.json":
        json.dumps({"directory": {"item": [{"name": "primary_doc.xml"}, {"name": "q3.xml"}]}}).encode(),
    "https://www.sec.gov/Archives/edgar/data/1067983/000126000001/index.json":
        json.dumps({"directory": {"item": [{"name": "primary_doc.xml"}, {"name": "q2.xml"}]}}).encode(),
    "https://www.sec.gov/Archives/edgar/data/1067983/000126000002/q3.xml": Q3,
    "https://www.sec.gov/Archives/edgar/data/1067983/000126000001/q2.xml": Q2,
    "https://www.sec.gov/files/company_tickers.json": json.dumps({
        "0": {"ticker": "AAPL", "title": "Apple Inc."},
        "1": {"ticker": "GOOGL", "title": "Alphabet Inc."}, "2": {"ticker": "GOOG", "title": "Alphabet Inc."},
        "3": {"ticker": "DHI", "title": "HORTON D R INC /DE/"},
        "4": {"ticker": "NVDA", "title": "NVIDIA CORP"}, "5": {"ticker": "KHC", "title": "Kraft Heinz Co"},
        "6": {"ticker": "BAC", "title": "BANK OF AMERICA CORP /DE/"},
        "7": {"ticker": "BAC-PB", "title": "BANK OF AMERICA CORP /DE/"},
        "8": {"ticker": "BACRP", "title": "BANK OF AMERICA CORP /DE/"}}).encode(),
}


@pytest.fixture(autouse=True)
def fake_sec(monkeypatch, tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        if url not in FILES:
            raise ValueError(f"unexpected url {url}")
        return FILES[url]
    monkeypatch.setattr(sec13f, "fetch", fetch)
    monkeypatch.setattr(sec13f, "CACHE_DIR", tmp_path / "sec")
    monkeypatch.setattr(sec13f, "_ticker_index", None)
    monkeypatch.setattr(sec13f, "load_managers", lambda settings=None: list(sec13f.DEFAULT_MANAGERS))
    return calls


def test_normalise_matches_sec_titles():
    assert sec13f.normalise("HORTON D R INC /DE/") == sec13f.normalise("D R HORTON INC")
    assert sec13f.normalise("BANK OF AMER CORP") == sec13f.normalise("BANK OF AMERICA CORP /DE/")
    assert sec13f.normalise("APPLIED MATLS INC") == sec13f.normalise("APPLIED MATERIALS INC /DE")


def test_portfolio_merges_rows_and_maps_tickers():
    p = sec13f.portfolio("buffett")
    assert p["as_of"] == "2026-09-30" and p["positions"] == 4
    aapl = p["holdings"][0]
    assert aapl["ticker"] == "AAPL" and aapl["shares"] == 70 and aapl["weight_pct"] == pytest.approx(70.0)
    by_cusip = {h["cusip"]: h for h in p["holdings"]}
    assert by_cusip["02079K107"]["ticker"] == "GOOG"          # share class from the CUSIP table
    assert by_cusip["23331A109"]["ticker"] == "DHI"           # word order differs from the SEC title
    assert by_cusip["67066G104"]["put_call"] == "PUT"


def test_amendments_are_skipped():
    fs = sec13f.filings_13f(1067983)
    assert [f.period for f in fs] == ["2026-09-30", "2026-06-30"]
    assert all(f.form == "13F-HR" for f in fs)


def test_quarter_changes():
    c = sec13f.changes("Berkshire")
    rows = {(r["ticker"], r["put_call"]): r for r in c["changes"]}
    assert rows[("AAPL", None)]["action"] == "reduced" and rows[("AAPL", None)]["shares_change_pct"] == -30.0
    assert rows[("GOOG", None)]["action"] == "added"
    assert rows[("KHC", None)]["action"] == "exited"
    assert rows[("NVDA", "PUT")]["action"] == "new" and rows[("DHI", None)]["action"] == "new"
    assert c["counts"] == {"new": 2, "exited": 1, "added": 1, "reduced": 1}


def test_famous_moves_and_errors():
    m = sec13f.famous_moves("nvda")
    assert [(x["manager"], x["action"], x["put_call"]) for x in m["moves"]] == [("Warren Buffett", "new", "PUT")]
    assert "Bill Ackman" in m["errors"]      # no fake data for the others: reported, not raised


def test_filings_are_cached(fake_sec):
    sec13f.portfolio("buffett")
    n = len(fake_sec)
    sec13f.portfolio("buffett")
    assert len(fake_sec) == n


def test_preferred_shares_ignored():
    h = [sec13f.Holding("BANK OF AMER CORP", "COM", "060505104", 1, 1)]
    sec13f.map_tickers(h)
    assert h[0].ticker == "BAC"


def test_manager_lookup():
    assert sec13f.find_manager("ark").name == "Cathie Wood"
    assert sec13f.find_manager("1067983").filer == "Berkshire Hathaway"
    with pytest.raises(ValueError, match="No tracked manager"):
        sec13f.find_manager("soros")


# ---- market map -------------------------------------------------------------

def fake_history(symbol, period="1y", interval="1d"):
    slope = {"XLE": 0.5, "SPY": 0.1, "^VIX": 0.0}.get(symbol, -0.1)
    base = 15.0 if symbol == "^VIX" else 100.0
    return {"bars": [{"close": base + slope * i} for i in range(250)]}


def test_overview_ranks_against_spy(monkeypatch):
    monkeypatch.setattr(market.data, "price_history", fake_history)
    o = market.overview()
    assert o["sectors_ranked"][0]["sector"] == "energy" and o["sectors_ranked"][0]["vs_spy_3m"] > 0
    assert o["regime"]["label"] == "risk_on" and o["regime"]["vix"] == 15.0
    assert market.rsi([1, 2, 3] * 10) is not None


def test_theme_members(monkeypatch):
    monkeypatch.setattr(market.data, "fund_holdings", lambda s: {"top_holdings": [
        {"symbol": "IONQ", "Name": "IonQ", "Holding Percent": 0.02},
        {"symbol": "3443.TW", "Name": "Foreign", "Holding Percent": 0.03}]})
    t = market.theme_members("Quantum")
    assert "IONQ" in t["core"] and [m["symbol"] for m in t["etf_members"]] == ["IONQ"]
    with pytest.raises(ValueError):
        market.theme_members("astrology")


# ---- news -------------------------------------------------------------------

def test_lexicon():
    assert lexicon_tone("Nvidia beats estimates, raises guidance") == ("bullish", "high")
    assert lexicon_tone("IonQ shares plunge after lawsuit")[0] == "bearish"
    assert lexicon_tone("Company holds annual meeting") == ("neutral", "low")


def test_news_store(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    st = NewsStore(tmp_path / "news.jsonl")
    r = st.record([
        {"title": "Nvidia beats estimates", "date": now.isoformat(), "url": "https://x.test/a?utm=1", "symbols": ["nvda"]},
        {"title": "Fed holds rates", "date": (now - timedelta(days=2)).isoformat(), "url": "https://x.test/b"},
        {"title": "Old story", "date": (now - timedelta(days=30)).isoformat(), "url": "https://x.test/c", "symbols": ["NVDA"]},
    ])
    assert r == {"added": 3, "updated": 0, "total": 3}
    # Same story again (tracking query dropped), now read by the agent and tagged for AMD too.
    r = st.record([{"title": "Nvidia beats estimates", "url": "https://x.test/a", "symbols": ["AMD"],
                    "sentiment": "bearish", "impact": "medium", "why": "guide below whisper number"}])
    assert r["updated"] == 1 and r["added"] == 0
    w = st.window("NVDA")
    assert [i["title"] for i in w["items"]] == ["Nvidia beats estimates", "Fed holds rates"]
    first = w["items"][0]
    assert first["symbols"] == ["AMD", "NVDA"] and first["tagged_by"] == "agent" and first["sentiment"] == "bearish"
    assert w["tone_by_symbol"]["NVDA"]["net_score"] == -2
    assert st.window("NVDA", include_market=False)["count"] == 1
    with pytest.raises(ValueError):
        st.record([{"title": "x", "sentiment": "moon"}])


def test_collect_tags_market_news(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc).isoformat()
    monkeypatch.setattr("forecaster.knowledge.news.data.news",
                        lambda s, d: {"articles": [{"title": f"{s} story", "date": now, "url": f"https://x.test/{s}"}]})
    st = NewsStore(tmp_path / "news.jsonl")
    assert st.collect(["SPY", "IONQ"])["added"] == 2
    tags = {i["title"]: i["symbols"] for i in st.window()["items"]}
    assert tags == {"SPY story": ["MARKET"], "IONQ story": ["IONQ"]}


def test_server_tools():
    from forecaster.knowledge.server import app
    tools = {t.name: t for t in asyncio.run(app.list_tools())}
    assert len(tools) == 11
    writers = {n for n, t in tools.items() if not t.annotations.read_only_hint}
    assert writers == {"collect_news", "record_news", "evidence_loop"}
    assert not any(t.annotations.destructive_hint for t in tools.values())
    assert not any(w in n for n in tools for w in ("order", "buy", "sell", "place"))


@pytest.mark.skipif(not os.environ.get("KNOWLEDGE_LIVE"), reason="set KNOWLEDGE_LIVE=1 to hit SEC EDGAR")
def test_live_berkshire(monkeypatch):
    monkeypatch.setattr(sec13f, "fetch", sec13f._http_get)
    p = sec13f.portfolio("1067983", top=5)
    assert p["positions"] > 10 and p["holdings"][0]["ticker"]
