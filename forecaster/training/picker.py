"""Which 100 stocks to forecast today: 50 in the news, 50 rotating through the S&P 500.

The rotating half matters: headline stocks are unusual, and a model trained only on them learns
only about them. The rotation walks a shuffled list, so every member comes up about every 10 days.
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from ..knowledge import market, pattern_study
from ..knowledge.news import NewsStore, _parse_date, lexicon_tone
from ..yfinance_mcp import data
from . import DIR

IN_NEWS = ROTATING = 50
RESERVE = 10               # extra rotating stocks, used when one of the 100 lacks price history
MIN_PRICE, MIN_CAP = 5.0, 2e9
SCREENS = ("most_actives", "day_gainers", "day_losers")
WEIGHT = {"low": 1, "medium": 2, "high": 3}


def sp500(today: date, path: Path = DIR / "universe.json", source=pattern_study.members) -> list[dict]:
    """Members with sector, refreshed monthly. An old copy is used if the refresh fails."""
    old = json.loads(path.read_text()) if path.exists() else None
    if old and (today - date.fromisoformat(old["on"])).days < 30:
        return old["members"]
    try:
        members = source()
    except Exception:
        if old:
            return old["members"]
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"on": today.isoformat(), "members": members}))
    return members


def movers() -> list[str]:
    """Yahoo's most active stocks and biggest movers, large enough to trade easily."""
    import yfinance as yf
    out = []
    for name in SCREENS:
        try:
            quotes = yf.screen(name, count=40)["quotes"]
        except Exception:
            continue
        out += [q["symbol"] for q in quotes if q.get("quoteType") == "EQUITY" and q["symbol"].isalpha()
                and (q.get("regularMarketPrice") or 0) >= MIN_PRICE and (q.get("marketCap") or 0) >= MIN_CAP]
    return list(dict.fromkeys(out))


def headlines(symbols: list[str], fetch=data.news, workers: int = 6) -> dict[str, list[dict]]:
    def one(s):
        try:
            return s, fetch(s, 14)["articles"]
        except Exception:
            return s, []
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, symbols))


def heat(items: list[dict], now: datetime) -> int:
    """How much a stock is in the news: headlines of the last day and a half, by impact."""
    fresh = [i for i in items if (d := _parse_date(i.get("date"))) and now - d < timedelta(hours=36)]
    return sum(WEIGHT[i.get("impact") or lexicon_tone(i["title"])[1]] for i in fresh)


def stories(news: NewsStore, now: datetime) -> dict[str, list[dict]]:
    """Stories the agent read itself (this morning's web search), per stock."""
    out: dict[str, list[dict]] = {}
    for i in news._load().values():
        d = _parse_date(i.get("recorded_at"))
        if i.get("tagged_by") == "agent" and d and now - d < timedelta(days=14):
            for s in i["symbols"]:
                out.setdefault(s, []).append(i)
    return out


def rotation(members: list[str], turn: int, n: int = ROTATING, skip=()) -> list[str]:
    order = sorted(members)
    random.Random(2027).shuffle(order)
    start = turn * n % len(order)
    line = order[start:] + order[:start]
    return [s for s in line if s not in skip][:n]


def pick(today: date, turn: int, news: NewsStore, excluded=(), now: datetime | None = None,
         members=None, move=movers, get=headlines) -> list[dict]:
    """100 stocks and then the reserve, in that order."""
    now = now or datetime.now(timezone.utc)
    members = members or sp500(today)
    sector = {m["symbol"]: m["sector"] for m in members}
    read = stories(news, now)
    fresh_read = {s for s, items in read.items() if heat([{**i, "date": i["recorded_at"]} for i in items], now)}
    themes = list(dict.fromkeys(s for v in market.CORE.values() for s in v))
    # Read stories first, then movers, then your themes; the hottest 50 of these make the list.
    pool = [s for s in dict.fromkeys([*sorted(fresh_read), *move(), *themes])
            if s.replace("-", "").isalpha() and s != "MARKET" and s not in excluded][:110]
    found = get(pool)
    pool.sort(key=lambda s: (s not in fresh_read, -heat(found[s], now)))
    hot = pool[:IN_NEWS]
    rest = rotation([m["symbol"] for m in members if m["symbol"] not in excluded], turn,
                    IN_NEWS + ROTATING - len(hot) + RESERVE, hot)
    found.update(get(rest))
    return [{"symbol": s, "group": g, "gics": sector.get(s), "headlines": found.get(s, []), "read": read.get(s, [])}
            for g, names in (("news", hot), ("rotating", rest)) for s in names]
