"""Read-only Yahoo Finance data, shaped as plain JSON for the MCP server.

Everything here is a pure function of a yfinance Ticker, so tests can pass fake tickers.
Yahoo data is unofficial and can be delayed or incomplete; every response says where it came from.
"""
from __future__ import annotations

import difflib
import math
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

SOURCE = "Yahoo Finance via yfinance (unofficial, may be delayed)"
SYMBOL_RE = re.compile(r"^[A-Za-z0-9.\-^=]{1,15}$")
PERIODS = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}
INTERVALS = {"1m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"}
MAX_ROWS = 400
MAX_SCAN_SYMBOLS = 60

QUOTE_FIELDS = [
    "shortName", "currentPrice", "previousClose", "open", "dayLow", "dayHigh", "regularMarketChangePercent",
    "fiftyTwoWeekLow", "fiftyTwoWeekHigh", "fiftyDayAverage", "twoHundredDayAverage",
    "volume", "averageVolume", "marketCap", "beta", "sector", "industry", "exchange", "currency",
]
FUNDAMENTAL_FIELDS = {
    "valuation": ["trailingPE", "forwardPE", "pegRatio", "priceToBook", "priceToSalesTrailing12Months",
                  "enterpriseToEbitda", "enterpriseToRevenue"],
    "growth": ["revenueGrowth", "earningsGrowth", "earningsQuarterlyGrowth", "trailingEps", "forwardEps"],
    "profitability": ["grossMargins", "operatingMargins", "profitMargins", "returnOnEquity", "returnOnAssets"],
    "balance_sheet": ["totalCash", "totalDebt", "debtToEquity", "currentRatio", "quickRatio", "freeCashflow"],
    "dividends": ["dividendYield", "dividendRate", "payoutRatio", "exDividendDate"],
    "ownership": ["heldPercentInsiders", "heldPercentInstitutions", "sharesOutstanding", "floatShares",
                  "shortRatio", "shortPercentOfFloat"],
}


# ---------------------------------------------------------------- tickers
def _default_factory(symbol: str):
    import yfinance as yf
    return yf.Ticker(symbol)


ticker_factory: Callable[[str], Any] = _default_factory
_CACHE: dict[str, tuple[float, Any]] = {}
CACHE_SECONDS = 600


def ticker(symbol: str):
    symbol = check_symbol(symbol)
    hit = _CACHE.get(symbol)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    t = ticker_factory(symbol)
    _CACHE[symbol] = (time.time(), t)
    return t


def check_symbol(symbol: str) -> str:
    symbol = (symbol or "").strip().upper()
    if not SYMBOL_RE.match(symbol):
        raise ValueError(f"Invalid symbol {symbol!r}")
    return symbol


# ---------------------------------------------------------------- JSON helpers
def clean(v: Any) -> Any:
    """Make pandas/numpy values JSON-safe: NaN -> None, timestamps -> ISO strings."""
    if v is None or isinstance(v, (str, bool)):
        return v
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(v, int):
        return v
    if str(v) == "NaT":  # pandas missing timestamp (a datetime subclass)
        return None
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if hasattr(v, "isoformat"):  # pandas Timestamp
        try:
            return None if str(v) == "NaT" else v.isoformat()
        except ValueError:
            return None
    if hasattr(v, "item"):  # numpy scalar
        return clean(v.item())
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return str(v)


def records(df, index_name: str | None = None, limit: int = MAX_ROWS) -> list[dict]:
    if df is None or getattr(df, "empty", True):
        return []
    df = df.head(limit)
    if index_name:
        df = df.reset_index().rename(columns={df.index.name or "index": index_name})
    return [{str(k): clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def suggest(name: str, fields: list[str]) -> list[str]:
    """Close field names for a typo or a guess like peRatio -> trailingPE, forwardPE."""
    lower = {f.lower(): f for f in fields}
    out = [lower[m] for m in difflib.get_close_matches(name.lower(), list(lower), n=5, cutoff=0.6)]
    stem = re.sub(r"(ratio|percent|pct|price|value)$", "", name.lower()) or name.lower()
    out += [f for f in fields if stem in f.lower() and f not in out]
    return out[:5]


def _info(t) -> dict:
    try:
        info = t.info or {}
    except Exception as e:  # yfinance raises on unknown symbols in some versions
        raise ValueError(f"No Yahoo Finance data for {getattr(t, 'ticker', 'this symbol')}: {e}") from e
    if not info or (len(info) <= 2 and "trailingPegRatio" in info) or not (info.get("quoteType") or info.get("shortName")):
        raise ValueError(f"No Yahoo Finance data for {getattr(t, 'ticker', 'this symbol')}; check the ticker")
    return info


def _envelope(symbol: str, **data) -> dict:
    return {"symbol": symbol, "source": SOURCE, "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"), **data}


# ---------------------------------------------------------------- tools
def quote(symbol: str) -> dict:
    t = ticker(symbol)
    info = _info(t)
    q = {f: clean(info.get(f)) for f in QUOTE_FIELDS}
    # ETFs and indexes carry the price under other fields.
    if q["currentPrice"] is None:
        q["currentPrice"] = next((clean(info[k]) for k in ("regularMarketPrice", "navPrice", "previousClose")
                                  if clean(info.get(k)) is not None), None)
    q["quoteType"] = info.get("quoteType")
    return _envelope(check_symbol(symbol), quote=q)


def metrics(symbol: str, names: list[str] | None = None) -> dict:
    info = _info(ticker(symbol))
    if not names:
        return _envelope(check_symbol(symbol), available_metrics=sorted(info))
    found = {n: clean(info[n]) for n in names if n in info}
    missing = [n for n in names if n not in info]
    hints = {n: suggest(n, list(info)) for n in missing}
    return _envelope(check_symbol(symbol), metrics=found, missing=missing, suggestions=hints)


def price_history(symbol: str, period: str = "1mo", interval: str = "1d") -> dict:
    if period not in PERIODS:
        raise ValueError(f"period must be one of {sorted(PERIODS)}")
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {sorted(INTERVALS)}")
    df = ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"No price history for {symbol}")
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    rows = records(df[cols].tail(MAX_ROWS), index_name="date")
    rows = [{k.lower(): v for k, v in r.items()} for r in rows]
    first, last = rows[0]["close"], rows[-1]["close"]
    return _envelope(check_symbol(symbol), period=period, interval=interval, adjusted=True,
                     change_pct=round((last - first) / first * 100, 3) if first else None,
                     truncated=len(df) > MAX_ROWS, bars=rows)


def fundamentals(symbol: str) -> dict:
    info = _info(ticker(symbol))
    return _envelope(check_symbol(symbol),
                     **{group: {f: clean(info.get(f)) for f in fields} for group, fields in FUNDAMENTAL_FIELDS.items()})


def analyst_view(symbol: str, days: int = 90) -> dict:
    t = ticker(symbol)
    info = _info(t)
    targets = {k: clean(info.get(k)) for k in
               ["targetLowPrice", "targetMeanPrice", "targetMedianPrice", "targetHighPrice",
                "recommendationKey", "recommendationMean", "numberOfAnalystOpinions"]}
    changes = []
    ud = getattr(t, "upgrades_downgrades", None)
    if ud is not None and not ud.empty:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        for when, row in ud.iterrows():
            ts = when.to_pydatetime() if hasattr(when, "to_pydatetime") else when
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts >= cutoff:
                changes.append({"date": ts.date().isoformat(), **{str(k): clean(v) for k, v in row.items()}})
    return _envelope(check_symbol(symbol), targets=targets, rating_changes_days=days, rating_changes=changes[:50])


def holders(symbol: str) -> dict:
    t = ticker(symbol)
    major = {}
    mh = getattr(t, "major_holders", None)
    if mh is not None and not mh.empty:
        col = mh.columns[0]
        major = {str(k): clean(v) for k, v in mh[col].items()}
    return _envelope(
        check_symbol(symbol),
        note="Yahoo lists only the 10 largest holders of each kind, from quarterly 13F / fund filings. "
             "pctChange is the change in shares held versus the previous filing.",
        breakdown=major,
        institutions=records(getattr(t, "institutional_holders", None)),
        mutual_funds=records(getattr(t, "mutualfund_holders", None)),
    )


def find_fund_positions(holder: str, symbols: list[str]) -> dict:
    """Which of these stocks list `holder` among their top-10 holders (reverse lookup)."""
    needle = holder.strip().lower()
    if len(needle) < 3:
        raise ValueError("holder name must be at least 3 characters")
    if len(symbols) > MAX_SCAN_SYMBOLS:
        raise ValueError(f"scan at most {MAX_SCAN_SYMBOLS} symbols per call")
    found, errors = [], {}
    for sym in symbols:
        try:
            h = holders(sym)
        except Exception as e:
            errors[check_symbol(sym) if SYMBOL_RE.match(sym.strip()) else sym] = str(e)
            continue
        for kind in ("institutions", "mutual_funds"):
            for row in h[kind]:
                if needle in str(row.get("Holder", "")).lower():
                    found.append({"symbol": h["symbol"], "list": kind, **row})
    return {"holder": holder, "source": SOURCE, "scanned": len(symbols),
            "note": "Only finds stocks where this holder is a top-10 holder. "
                    "Use the SEC 13F filing for the full portfolio.",
            "positions": found, "errors": errors}


def _classify(text: str) -> str:
    t = (text or "").lower()
    for word, kind in [("purchase", "buy"), ("buy", "buy"), ("sale", "sell"), ("sold", "sell"),
                       ("award", "award"), ("grant", "award"), ("exercise", "exercise"),
                       ("conversion", "exercise"), ("gift", "gift")]:
        if word in t:
            return kind
    return "other"


def insider_trades(symbol: str, days: int = 90, insider: str | None = None) -> dict:
    df = getattr(ticker(symbol), "insider_transactions", None)
    rows = records(df)
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    out = []
    for r in rows:
        start = str(r.get("Start Date") or "")[:10]
        if start and start < cutoff:
            continue
        if insider and insider.lower() not in str(r.get("Insider", "")).lower():
            continue
        out.append({"date": start, "insider": r.get("Insider"), "position": r.get("Position"),
                    "type": _classify(r.get("Text", "")), "shares": r.get("Shares"), "value": r.get("Value"),
                    "detail": r.get("Text"), "ownership": r.get("Ownership")})
    buys = sum(1 for o in out if o["type"] == "buy")
    sells = sum(1 for o in out if o["type"] == "sell")
    buyers = {o["insider"] for o in out if o["type"] == "buy"}
    return _envelope(check_symbol(symbol), days=days, open_market_buys=buys, open_market_sells=sells,
                     cluster_buying=len(buyers) >= 3, trades=out)


def fund_holdings(symbol: str) -> dict:
    t = ticker(symbol)
    fd = getattr(t, "funds_data", None)
    if fd is None:
        raise ValueError(f"{symbol} has no fund data (is it an ETF or mutual fund?)")
    try:
        top = records(fd.top_holdings, index_name="symbol")
    except Exception as e:
        raise ValueError(f"{symbol} has no fund holdings data: {e}") from e
    sectors = {}
    try:
        sectors = clean(fd.sector_weightings or {})
    except Exception:
        pass
    return _envelope(check_symbol(symbol), note="Top holdings only, as published by Yahoo.",
                     top_holdings=top, sector_weights=sectors)


def news(symbol: str, days: int = 14) -> dict:
    items = getattr(ticker(symbol), "news", None) or []
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    out = []
    for it in items:
        c = it.get("content", it)
        title = c.get("title")
        when = c.get("pubDate") or c.get("displayTime")
        if not when and c.get("providerPublishTime"):
            when = datetime.fromtimestamp(c["providerPublishTime"], timezone.utc).isoformat()
        try:
            ts = datetime.fromisoformat(str(when).replace("Z", "+00:00"))
        except ValueError:
            ts = None
        if ts and ts < cutoff:
            continue
        url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or c.get("link")
        publisher = (c.get("provider") or {}).get("displayName") or c.get("publisher")
        if title:
            out.append({"date": ts.isoformat() if ts else None, "title": title, "publisher": publisher, "url": url})
    return _envelope(check_symbol(symbol), days=days,
                     note="Headlines and links only; open the link for the full story.", articles=out)


def earnings(symbol: str) -> dict:
    t = ticker(symbol)
    cal = {}
    try:
        cal = clean(t.calendar or {})
    except Exception:
        pass
    history = []
    try:
        history = records(t.earnings_dates, index_name="date", limit=12)
    except Exception:
        pass
    return _envelope(check_symbol(symbol), upcoming=cal, recent_and_scheduled=history)
