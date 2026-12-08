"""Market map: the whole US market seen through its sectors, your themes and the market regime.

Sectors are the 11 SPDR sector ETFs (together they make up the S&P 500). Themes are ETFs
that hold the stocks of a theme; their top holdings are the theme's members. Each is
ranked by its return against SPY, so Layer 3 knows which way money is moving.
"""
from __future__ import annotations

from ..yfinance_mcp import data

SECTORS = {
    "technology": "XLK", "communication": "XLC", "consumer_discretionary": "XLY",
    "consumer_staples": "XLP", "energy": "XLE", "financials": "XLF", "health_care": "XLV",
    "industrials": "XLI", "materials": "XLB", "real_estate": "XLRE", "utilities": "XLU",
}
THEMES = {
    "ai": ["AIQ", "BOTZ"],
    "semiconductors": ["SMH", "SOXX"],
    "quantum": ["QTUM"],
    "clean_energy": ["ICLN", "TAN"],
    "nuclear": ["URA", "NLR"],
    "cybersecurity": ["CIBR"],
    "innovation": ["ARKK"],
}
# Pure plays the ETFs' top 10 can miss (QTUM, for one, is equal-weighted). Edit freely.
CORE = {
    "ai": ["NVDA", "MSFT", "GOOGL", "META", "AMD", "AVGO", "PLTR", "TSM"],
    "semiconductors": ["NVDA", "AVGO", "AMD", "TSM", "MU", "ASML", "AMAT", "LRCX"],
    "quantum": ["IONQ", "RGTI", "QBTS", "QUBT", "IBM", "GOOGL", "HON"],
    "clean_energy": ["FSLR", "ENPH", "NEE", "BE", "PLUG", "SEDG"],
    "nuclear": ["CEG", "VST", "CCJ", "OKLO", "SMR", "BWXT"],
    "cybersecurity": ["CRWD", "PANW", "ZS", "FTNT", "NET"],
    "innovation": ["TSLA", "COIN", "ROKU", "PLTR", "HOOD"],
}
BENCHMARK = "SPY"
DEFENSIVE = {"consumer_staples", "health_care", "utilities"}


def _closes(symbol: str, period: str = "1y") -> list[float]:
    bars = data.price_history(symbol, period, "1d")["bars"]
    return [b["close"] for b in bars if b.get("close") is not None]


def _ret(closes: list[float], days: int) -> float | None:
    if len(closes) <= days:
        return None
    return round((closes[-1] / closes[-1 - days] - 1) * 100, 2)


def _sma(closes: list[float], n: int) -> float | None:
    return sum(closes[-n:]) / n if len(closes) >= n else None


def rsi(closes: list[float], n: int = 14) -> float | None:
    if len(closes) <= n:
        return None
    gains = losses = 0.0
    for a, b in zip(closes[-n - 1:-1], closes[-n:]):
        d = b - a
        gains += max(d, 0)
        losses += max(-d, 0)
    if losses == 0:
        return 100.0
    return round(100 - 100 / (1 + gains / losses), 1)


def trend(symbol: str) -> dict:
    c = _closes(symbol)
    if not c:
        raise ValueError(f"No prices for {symbol}")
    sma50, sma200 = _sma(c, 50), _sma(c, 200)
    return {"symbol": symbol, "last": round(c[-1], 2),
            "ret_1w": _ret(c, 5), "ret_1m": _ret(c, 21), "ret_3m": _ret(c, 63), "ret_6m": _ret(c, 126),
            "above_50d": c[-1] > sma50 if sma50 else None, "above_200d": c[-1] > sma200 if sma200 else None,
            "rsi14": rsi(c)}


def _rank(rows: list[dict], bench: dict) -> list[dict]:
    for r in rows:
        r["vs_spy_1m"] = round(r["ret_1m"] - bench["ret_1m"], 2) if r.get("ret_1m") is not None else None
        r["vs_spy_3m"] = round(r["ret_3m"] - bench["ret_3m"], 2) if r.get("ret_3m") is not None else None
    return sorted(rows, key=lambda r: (r["vs_spy_3m"] is None, -(r["vs_spy_3m"] or 0)))


def regime() -> dict:
    """Risk-on or risk-off: SPY against its moving averages, VIX level, and whether
    defensive sectors are leading."""
    spy = trend(BENCHMARK)
    vix = _closes("^VIX", "3mo")
    v = round(vix[-1], 2) if vix else None
    score = sum([bool(spy["above_50d"]), bool(spy["above_200d"]), v is not None and v < 20]) \
        - sum([v is not None and v > 30])
    label = "risk_on" if score >= 3 else "risk_off" if score <= 1 else "mixed"
    return {"spy": spy, "vix": v, "vix_note": "below 20 calm, 20-30 nervous, above 30 fear",
            "label": label}


def overview() -> dict:
    bench = trend(BENCHMARK)
    sectors, errors = [], {}
    for name, etf in SECTORS.items():
        try:
            sectors.append({"sector": name, **trend(etf)})
        except Exception as e:
            errors[etf] = str(e)
    themes = []
    for name, etfs in THEMES.items():
        for etf in etfs:
            try:
                themes.append({"theme": name, **trend(etf)})
            except Exception as e:
                errors[etf] = str(e)
    sectors, themes = _rank(sectors, bench), _rank(themes, bench)
    lead = [s["sector"] for s in sectors[:3]]
    reg = regime()
    if sum(s in DEFENSIVE for s in lead) >= 2:
        reg["note"] = "defensive sectors lead: investors are cautious"
    return {"regime": reg, "sectors_ranked": sectors, "themes_ranked": themes,
            "leading_sectors": lead, "lagging_sectors": [s["sector"] for s in sectors[-3:]],
            "errors": errors or None,
            "note": "Ranked by 3-month return minus SPY's. Yahoo data, may lag Robinhood by minutes."}


def theme_members(theme: str, limit: int = 15) -> dict:
    key = theme.strip().lower().replace(" ", "_")
    etfs = THEMES.get(key) or ([SECTORS[key]] if key in SECTORS else None)
    if not etfs:
        raise ValueError(f"Unknown theme {theme!r}. Themes: {', '.join(THEMES)}; sectors: {', '.join(SECTORS)}")
    members: dict[str, dict] = {}
    for etf in etfs:
        for h in data.fund_holdings(etf).get("top_holdings", []):
            sym = h.get("symbol")
            if not sym or "." in sym:        # US listings only
                continue
            m = members.setdefault(sym, {"symbol": sym, "name": h.get("Name"), "in": [], "max_weight_pct": 0.0})
            m["in"].append(etf)
            w = (h.get("Holding Percent") or 0) * 100
            m["max_weight_pct"] = round(max(m["max_weight_pct"], w), 2)
    rows = sorted(members.values(), key=lambda m: (-len(m["in"]), -m["max_weight_pct"]))[:limit]
    return {"theme": key, "etfs": etfs, "core": CORE.get(key, []), "etf_members": rows,
            "note": "core: hand-picked pure plays (edit CORE in forecaster/knowledge/market.py). "
                    "etf_members: US top holdings of the theme ETFs (Yahoo lists the top 10 of each)."}
