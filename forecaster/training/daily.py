"""The two daily runs.

morning(): pick 100 stocks, run each through Layer 2's evidence and the model, and lock the
forecasts before the open. A locked day is never rewritten; a day that misses the open is skipped.
evening(): score every forecast that has come due. A missed evening is caught up by the next one.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..knowledge import evidence, technicals as tech
from ..knowledge.news import NewsStore, lexicon_tone
from ..yfinance_mcp import data
from . import DIR, LENGTHS, TOP, days, headstart, model as mdl, picker

EVIDENCE_SECONDS = 420          # slow sources are left out rather than missing the open
SLOW = ("earnings", "fundamentals", "analysts", "insiders", "funds_13f")
GIVE_UP_DAYS = 10               # a price still missing this many days after it was due is written off


# ---- morning ---------------------------------------------------------------

def tone(items: list[dict], scale: float) -> float:
    net = 0
    for i in items:
        t, impact = (i["sentiment"], i["impact"]) if i.get("sentiment") else lexicon_tone(i["title"])
        net += {"bullish": 1, "bearish": -1}.get(t, 0) * picker.WEIGHT[impact]
    return evidence._tanh(net, scale)


def slow_evidence(symbol: str) -> tuple[dict, dict]:
    """Layer 2's own collectors, one stock. A source that fails is unknown, not zero."""
    ctx = evidence.Context(symbol, "medium", {}, 20.0)
    ctx.info = data._info(data.ticker(symbol))
    out = {}
    for name in SLOW:
        try:
            e = evidence.COLLECTORS[name](ctx)
            out[name] = round(float(e.score), 3) if e.status == "ok" and e.score is not None else None
        except Exception:
            out[name] = None
    return out, {"sector": ctx.info.get("sector")}


def gather(symbols: list[str], seconds: float = EVIDENCE_SECONDS, one=slow_evidence, workers: int = 6) -> dict:
    ex = ThreadPoolExecutor(workers)
    jobs = {s: ex.submit(one, s) for s in symbols}
    done, _ = wait(jobs.values(), timeout=seconds)
    ex.shutdown(wait=False, cancel_futures=True)
    return {s: f.result() for s, f in jobs.items() if f in done and not f.exception()}


def sector_score(sector: str | None, bars: dict[str, pd.DataFrame]) -> float | None:
    etf = evidence.SECTOR_ETF.get(sector or "")
    if etf not in bars:
        return None
    r = lambda s: bars[s]["Close"].iloc[-1] / bars[s]["Close"].iloc[-64] - 1
    return round(evidence._tanh((r(etf) - r("SPY")) * 100, 8), 3)


def forecast_rows(picks: list[dict], bars: dict[str, pd.DataFrame], more: dict, model: dict, today: date) -> tuple[list, dict]:
    spy, vix = bars["SPY"], bars["^VIX"]["Close"]
    rows, dropped = [], {}
    for p in picks:
        if len(rows) == picker.IN_NEWS + picker.ROTATING:
            break
        df = bars.get(p["symbol"])
        if df is None or len(df) < 260 or (spy.index[-1] - df.index[-1]).days > 0:
            dropped[p["symbol"]] = "no recent or not enough prices"
            continue
        last = mdl.features(df, spy, vix).iloc[-1]
        if last[mdl.FEATURES].isna().any():
            dropped[p["symbol"]] = "signals incomplete"
            continue
        ev, info = more.get(p["symbol"], ({}, {}))
        ev = {"news_web": round(tone(p["read"], 4), 3) if p["read"] else None,
              "news_yahoo": round(tone(p["headlines"], 6), 3) if p["headlines"] else None,
              "sector": sector_score(info.get("sector"), bars), **{k: ev.get(k) for k in SLOW}}
        rows.append({"symbol": p["symbol"], "group": p["group"], "sector": info.get("sector") or p["gics"],
                     "last_close": round(float(df["Close"].iloc[-1]), 4), "vol20": round(float(last["vol20"]), 4),
                     "x": [round(float(last[f]), 4) for f in mdl.FEATURES], "evidence": ev,
                     "headlines": [h["title"] for h in (p["read"] + p["headlines"])[:3]], "f": {}})
    if not rows:
        return rows, dropped
    X = np.array([r["x"] for r in rows])
    E = np.array([[r["evidence"][k] or 0.0 for k in mdl.EVIDENCE] for r in rows])
    for k, n in LENGTHS.items():
        m = model["lengths"][k]
        z = mdl.price_logit(m["price"], X)
        prob = mdl.combine(z, E, m["evidence"])
        best = set(np.argsort(-np.abs(prob - 0.5), kind="stable")[:TOP].tolist())
        for i, r in enumerate(rows):
            q = float(prob[i])
            r["f"][k] = {"up": round(q, 4), "call": "up" if q >= .5 else "down", "confidence": round(max(q, 1 - q), 4),
                         "move_pct": round(mdl.expected_move(q, r["vol20"], n), 2), "z": round(float(z[i]), 4), "top": i in best}
    return rows, dropped


def fingerprint(day: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in day.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()


def locked_days(folder: Path = DIR) -> list[dict]:
    """Every locked day, oldest first. A file changed after locking stops everything."""
    out = []
    for f in sorted((folder / "days").glob("*.json")):
        d = json.loads(f.read_text())
        if fingerprint(d) != d["sha256"]:
            raise ValueError(f"{f.name} was changed after it was locked")
        out.append(d)
    return out


def morning(folder: Path = DIR, now: datetime | None = None, practice: bool = False, excluded=(), pick=picker.pick,
            fetch=headstart.fetch, more=gather, news: NewsStore | None = None, log=print) -> dict | None:
    clock = (lambda: now) if now else days.now_ny
    today = clock().astimezone(days.NY).date()
    if practice:
        folder = folder / "practice"
    path = folder / "days" / f"{today}.json"
    if not practice:
        why = ("the market is closed today" if not days.is_trading_day(today) else
               "today is already locked" if path.exists() else
               "the market has opened, and late forecasts do not count" if not days.before_open(clock()) else None)
        if why:
            log(f"No forecast: {why}.")
            return None
    model = mdl.load()
    if not model:
        raise ValueError("No model yet: run  python -m forecaster.cli train headstart  first")
    start = time.time()
    picks = pick(today, len(list((folder / "days").glob("*.json"))), news or NewsStore(), excluded)
    log(f"{len(picks)} stocks picked, reserves included ({time.time() - start:.0f}s)")
    names = [p["symbol"] for p in picks]
    bars = fetch(names + ["SPY", "^VIX", *evidence.SECTOR_ETF.values()], (today - timedelta(days=800)).isoformat())
    if not practice:                                  # only closes before today are known at this hour
        bars = {s: df[df.index < pd.Timestamp(today)] for s, df in bars.items()}
    extra = more(names)
    log(f"prices for {len(bars)}, Layer 2 evidence for {len(extra)} stocks ({time.time() - start:.0f}s)")
    rows, dropped = forecast_rows(picks, bars, extra, model, today)
    if len(rows) < 50:
        raise ValueError(f"Only {len(rows)} stocks had usable prices: not locking a day that thin")
    if not practice and not days.before_open(clock()):
        log("No forecast: the market opened before the forecasts were ready, and late ones do not count.")
        return None
    day = {"date": today.isoformat(), "locked_at": clock().isoformat(timespec="seconds"), "practice": practice,
           "model_version": model["version"], "prices_through": str(bars["SPY"].index[-1].date()),
           "market_state": str(tech.market_states(bars["SPY"].index[-1:], bars["SPY"], bars["^VIX"]["Close"])[-1]),
           "features": mdl.FEATURES, "rows": rows, "dropped": dropped}
    day["sha256"] = fingerprint(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(day))
    log(f"Locked {len(rows)} stocks x {len(LENGTHS)} lengths for {today}, fingerprint {day['sha256'][:12]}")
    return day


# ---- evening ---------------------------------------------------------------

def load_scores(folder: Path = DIR) -> dict[tuple[str, str], dict]:
    f = folder / "scores.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    return {(r["date"], r["length"]): r for r in rows}


def evening(folder: Path = DIR, now: datetime | None = None, fetch=headstart.fetch, log=print) -> list[dict]:
    """Score what is due: from the open of the forecast day to the close of its last day."""
    through = days.closed_through(now or days.now_ny())
    have, due = load_scores(folder), []
    for d in locked_days(folder):
        end = first = date.fromisoformat(d["date"])
        for k, n in LENGTHS.items():
            end = first
            for _ in range(n - 1):
                end = days.next_trading_day(end)
            if end <= through and (d["date"], k) not in have:
                due.append((d, k, first, end))
    if not due:
        log("Nothing is due yet.")
        return []
    names = sorted({r["symbol"] for d, *_ in due for r in d["rows"]})
    bars = fetch(names, (min(f for _, _, f, _ in due) - timedelta(days=5)).isoformat())
    out = []
    for d, k, first, end in due:
        got, missing = {}, []
        for r in d["rows"]:
            df = bars.get(r["symbol"])
            a, b = pd.Timestamp(first), pd.Timestamp(end)
            if df is None or a not in df.index or b not in df.index:
                missing.append(r["symbol"])
            else:
                got[r["symbol"]] = round(float(df.at[b, "Close"] / df.at[a, "Open"] - 1) * 100, 4)
        if len(missing) > 0.05 * len(d["rows"]) and (through - end).days < GIVE_UP_DAYS:
            log(f"{d['date']} {k}: {len(missing)} prices still missing, trying again next time")
            continue
        out.append({"date": d["date"], "length": k, "scored_through": end.isoformat(), "returns": got, "missing": missing})
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "scores.jsonl").open("a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    log(f"{len(out)} sets of forecasts scored")
    return out


def results(folder: Path = DIR) -> pd.DataFrame:
    """One row per scored forecast."""
    have, rows = load_scores(folder), []
    for d in locked_days(folder):
        for k in LENGTHS:
            s = have.get((d["date"], k))
            if not s:
                continue
            for r in d["rows"]:
                if r["symbol"] in s["returns"]:
                    f = r["f"][k]
                    rows.append({"day": d["date"], "length": k, "symbol": r["symbol"], "group": r["group"],
                                 "sector": r["sector"], "state": d["market_state"], "version": d["model_version"],
                                 "p": f["up"], "z": f["z"], "top": f["top"], "move": f["move_pct"],
                                 "ret": s["returns"][r["symbol"]], **{f"x_{a}": v for a, v in zip(d["features"], r["x"])},
                                 **{f"e_{a}": r["evidence"].get(a) for a in mdl.EVIDENCE}})
    return pd.DataFrame(rows)
