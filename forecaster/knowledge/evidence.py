"""The evidence loop: gather what a call needs until it can be decided, without asking anyone.

For one ticker and horizon it runs rounds:
  1. Fetch every required piece of evidence that is missing (technicals, market regime,
     sector, earnings, fundamentals, analysts, insiders, fund moves, news).
  2. Score the evidence and compute the confidence that a long trade wins.
  3. Decide:
       trade        confidence clears the horizon's tested bar, every required piece is in,
                    and the backtest validated this horizon.
       watch        it clears the bar but the horizon failed its backtest, so the number is
                    not proven; Layer 3 shows it as a watch item, not a trade.
       deepen       just under the bar: fetch extra evidence (weekly trend, 30-day news,
                    sector trend) and go round again.
       needs_agent  only web-search news is missing. The agent searches, records what it
                    finds with record_news(searched_symbols=[...]) and runs the loop again.
       pass         everything is in and the confidence is below the bar. No trade.

How confidence is built:
  - The technical signals give the starting probability, calibrated on thousands of past
    trades by the eval loop (backtest.py), so it means what it says.
  - Every other piece of evidence nudges it up or down in log-odds, by at most BETA per
    piece and TOTAL_NUDGE_CAP together, scaled by how reliable that kind of reason has proven in the live feedback loop.
    These nudges are not backtested (there is no history of past news or 13F timing), so
    they are kept small; the feedback loop grows or shrinks them as calls resolve.
  - For short calls, an earnings report inside the window pulls the confidence toward 50%:
    it is a coin flip the signals cannot see.

Changing markets: the technical probability and the trade bar come from the calibration
for today's market state (uptrend/downtrend x calm/volatile VIX). If the walk-forward test
found the model loses money in that state, or never tested it there, a call that clears
the bar is a watch item, not a trade.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import backtest, market, patterns, sec13f, technicals as tech
from .news import NewsStore
from ..yfinance_mcp import data

ROOT = Path(__file__).resolve().parent.parent.parent
DOSSIER_DIR = ROOT / "private" / "knowledge" / "dossiers"

BETA = 0.15              # largest log-odds nudge from one non-technical piece of evidence
TOTAL_NUDGE_CAP = 0.35   # all of them together: about +/-6 points around 75%. They are not
                         # backtested, so the tested technical probability stays in charge.
EARNINGS_SHRINK = 0.6    # log-odds kept when earnings fall inside the horizon
MAX_CONFIDENCE = 0.85    # nothing in markets deserves more
GREY_ZONE = 0.07         # this far under the bar triggers a deeper look
MAX_ROUNDS = 4
WEB_SEARCH_FRESH_DAYS = 2

CATEGORY = {
    "technicals": "technical", "weekly_trend": "technical", "regime": "macro", "sector": "macro",
    "sector_trend": "macro", "earnings": "fundamental", "fundamentals": "fundamental",
    "analysts": "fundamental", "insiders": "smart_money", "funds_13f": "smart_money",
    "news_yahoo": "news", "news_web": "news", "news_30d": "news",
}
REQUIRED = {
    "short": ["technicals", "regime", "sector", "earnings", "analysts", "news_yahoo", "news_web"],
    "medium": ["technicals", "regime", "sector", "earnings", "fundamentals", "analysts", "insiders",
               "news_yahoo", "news_web"],
    "long": ["technicals", "regime", "sector", "earnings", "fundamentals", "analysts", "insiders",
             "funds_13f", "news_yahoo", "news_web"],
}
DEEPEN = ["weekly_trend", "news_30d", "sector_trend"]
HORIZON_DAYS = {"short": 14, "medium": 90, "long": 182}


@dataclass
class Evidence:
    name: str
    status: str                      # ok | failed | needs_agent
    score: float | None = None       # -1 bearish .. +1 bullish (None for the technical prior)
    detail: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def category(self) -> str:
        return CATEGORY[self.name]


@dataclass
class Context:
    symbol: str
    horizon: str
    params: dict                     # this horizon's eval-loop result
    stop_pct: float
    info: dict = field(default_factory=dict)
    news: NewsStore = field(default_factory=NewsStore)


def _tanh(x: float, scale: float) -> float:
    return float(math.tanh(x / scale)) if x is not None and not (isinstance(x, float) and math.isnan(x)) else 0.0


def _num(v):
    return v if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)) else None


# ---- evidence collectors -------------------------------------------------------
# Each takes a Context and returns an Evidence. They are looked up in COLLECTORS so tests
# can replace them.

def ev_technicals(ctx: Context) -> Evidence:
    df = tech.load_bars(ctx.symbol, "5y")
    spy = tech.load_bars("SPY", "5y")
    try:
        vix = tech.load_bars("^VIX", "5y")["Close"]
    except Exception:
        vix = None
    sig = tech.signal_frame(df, spy, vix)
    last = sig.iloc[-1]
    w = ctx.params["weights"]
    state = str(tech.market_states(df.index[-1:], spy, vix)[-1])
    sp = (ctx.params.get("states") or {}).get(state)
    cal = backtest.Calibration.from_dict((sp or ctx.params)["calibration"])
    raw = tech.net_score(last, w)
    p0 = float(cal.apply(raw))
    if ctx.params.get("states"):
        state_info = {"name": state, "trade_bar": sp["trade_threshold"] if sp else ctx.params["trade_threshold"],
                      "status": sp["status"] if sp else "untested",
                      "out_of_sample": sp["out_of_sample"] if sp else None}
    else:                                       # model saved before market states existed
        state_info = {"name": state, "trade_bar": ctx.params["trade_threshold"], "status": "ok"}
    hv, lv = (s.to_numpy() for s in tech.swing_points(df))
    t = len(df) - 1
    res, sup = tech.levels_at(hv, lv, t, float(last["close"]), float(last["atr14"]))
    piv = tech.weekly_pivots(df)          # shown for reference; targets use the same swing levels as the backtest
    price = float(last["close"])
    levels = tech.trade_levels(price, float(last["atr14"]), "up", ctx.horizon, ctx.stop_pct, res, sup,
                               ctx.params.get("target_scale", 1.0), ctx.params.get("stop_mode", "fixed"))
    return Evidence("technicals", "ok", None, {
        "as_of": str(df.index[-1].date()), "price": round(price, 2), "raw_score": round(raw, 4),
        "calibrated_probability": round(p0, 4), "market_state": state_info,
        "volatility": {"annualised_20d_pct": round(float(last["vol20"]) * 100, 1),
                       "vs_own_1y_median": round(float(last["vol_ratio"]), 2)},
        "signals": {k: round(float(last[k]), 3) for k in tech.SIGNALS},
        "rsi14": round(float(last["rsi14"]), 1), "sma50": round(float(last["sma50"]), 2),
        "sma200": round(float(last["sma200"]), 2), "atr14": round(float(last["atr14"]), 2),
        "macd_hist": round(float(last["macd_hist"]), 3),
        "resistances": [round(x, 2) for x in res[:4]], "supports": [round(x, 2) for x in sup[:4]],
        "candles": {"last_3_days": patterns.recent(df), "note": "context only: a 2021 pattern map did no "
                    "better than similar stocks on 2022-2026 prices, so patterns do not move the confidence"},
        "weekly_pivots": piv, "levels": levels})


def ev_regime(ctx: Context) -> Evidence:
    r = market.regime()
    score = {"risk_on": 0.5, "mixed": 0.0, "risk_off": -0.5}[r["label"]]
    return Evidence("regime", "ok", score, {"label": r["label"], "vix": r["vix"],
                                            "spy_above_200d": r["spy"]["above_200d"]})


SECTOR_ETF = {"Technology": "XLK", "Communication Services": "XLC", "Consumer Cyclical": "XLY",
              "Consumer Defensive": "XLP", "Energy": "XLE", "Financial Services": "XLF", "Healthcare": "XLV",
              "Industrials": "XLI", "Basic Materials": "XLB", "Real Estate": "XLRE", "Utilities": "XLU"}


def _sector_etf(ctx: Context) -> str | None:
    return SECTOR_ETF.get(ctx.info.get("sector") or "")


def ev_sector(ctx: Context) -> Evidence:
    etf = _sector_etf(ctx)
    if not etf:
        return Evidence("sector", "ok", 0.0, {"note": f"no sector ETF for {ctx.info.get('sector')!r}"})
    s, spy = market.trend(etf), market.trend("SPY")
    rel = (s["ret_3m"] or 0) - (spy["ret_3m"] or 0)
    return Evidence("sector", "ok", _tanh(rel, 8), {"sector": ctx.info.get("sector"), "etf": etf,
                                                    "vs_spy_3m_pct": round(rel, 2)})


def ev_earnings(ctx: Context) -> Evidence:
    e = data.earnings(ctx.symbol)
    upcoming = (e.get("upcoming") or {}).get("Earnings Date")
    nxt = None
    if upcoming:
        first = upcoming[0] if isinstance(upcoming, list) else upcoming
        try:
            nxt = date.fromisoformat(str(first)[:10])
        except ValueError:
            nxt = None
    surprises = [_num(r.get("Surprise(%)")) for r in e.get("recent_and_scheduled", [])]
    surprises = [s for s in surprises if s is not None][:4]
    within = bool(nxt and 0 <= (nxt - date.today()).days <= HORIZON_DAYS[ctx.horizon])
    score = _tanh(sum(surprises) / len(surprises), 10) if surprises else 0.0
    return Evidence("earnings", "ok", score, {"next": nxt.isoformat() if nxt else None,
                                             "inside_horizon": within, "recent_surprises_pct": surprises})


def ev_fundamentals(ctx: Context) -> Evidence:
    i = ctx.info
    parts = []
    g = _num(i.get("revenueGrowth"))
    if g is not None:
        parts.append(_tanh(g, 0.2))
    tpe, fpe = _num(i.get("trailingPE")), _num(i.get("forwardPE"))
    if tpe and fpe and tpe > 0 and fpe > 0:
        parts.append(0.4 if fpe < tpe else -0.3)      # earnings expected to grow
    pm = _num(i.get("profitMargins"))
    if pm is not None:
        parts.append(0.3 if pm > 0 else -0.4)
    de = _num(i.get("debtToEquity"))
    if de is not None and de > 200:
        parts.append(-0.3)
    if not parts:
        return Evidence("fundamentals", "ok", 0.0, {"note": "no fundamentals on Yahoo"})
    return Evidence("fundamentals", "ok", float(np.mean(parts)), {
        "revenue_growth": g, "trailing_pe": tpe, "forward_pe": fpe, "profit_margin": pm, "debt_to_equity": de})


def ev_analysts(ctx: Context) -> Evidence:
    a = data.analyst_view(ctx.symbol, 30)
    tg = a["targets"]
    price = _num(ctx.info.get("currentPrice")) or _num(ctx.info.get("regularMarketPrice"))
    parts, d = [], {}
    if price and _num(tg.get("targetMeanPrice")):
        up = tg["targetMeanPrice"] / price - 1
        parts.append(_tanh(up, 0.25))
        d["target_upside_pct"] = round(up * 100, 1)
    if _num(tg.get("recommendationMean")):
        parts.append(max(-1.0, min(1.0, (3 - tg["recommendationMean"]) / 2)))
        d["recommendation_mean"] = tg["recommendationMean"]
    acts = [str(c.get("Action", "")).lower() for c in a.get("rating_changes", [])]
    net = sum(x == "up" for x in acts) - sum(x == "down" for x in acts)
    if acts:
        parts.append(_tanh(net, 2))
    d["changes_30d"] = {"up": sum(x == "up" for x in acts), "down": sum(x == "down" for x in acts)}
    return Evidence("analysts", "ok", float(np.mean(parts)) if parts else 0.0, d)


def ev_insiders(ctx: Context) -> Evidence:
    t = data.insider_trades(ctx.symbol, 90)
    b, s = t["open_market_buys"], t["open_market_sells"]
    score = 0.8 if t["cluster_buying"] else 0.3 if b > s else -0.1 if s > 0 else 0.0
    return Evidence("insiders", "ok", score, {"buys_90d": b, "sells_90d": s, "cluster_buying": t["cluster_buying"]})


def ev_funds_13f(ctx: Context) -> Evidence:
    m = sec13f.famous_moves(ctx.symbol)
    val = {"new": 1.0, "added": 0.6, "unchanged": 0.1, "reduced": -0.5, "exited": -1.0}
    total, used = 0.0, []
    for mv in m["moves"]:
        if mv["stale"]:
            continue
        v = val[mv["action"]] * (-1 if mv["put_call"] == "PUT" else 1)
        total += v
        used.append(f"{mv['manager']}: {mv['action']}{' (put)' if mv['put_call'] == 'PUT' else ''}")
    return Evidence("funds_13f", "ok", _tanh(total, 2), {"moves": used, "errors": m["errors"],
                                                         "note": "13F positions are weeks old"})


def _news_score(w: dict, symbol: str) -> float:
    t = w["tone_by_symbol"].get(symbol, {})
    return _tanh(t.get("net_score", 0), 6)


def ev_news_yahoo(ctx: Context) -> Evidence:
    ctx.news.collect([ctx.symbol, "SPY"])
    w = ctx.news.window(ctx.symbol, 14)
    return Evidence("news_yahoo", "ok", _news_score(w, ctx.symbol), {
        "items_14d": w["count"], "tone": w["tone_by_symbol"].get(ctx.symbol, {}),
        "latest": [f"{i['date'][:10] if i.get('date') else ''} {i['sentiment']}: {i['title']}" for i in w["items"][:5]]})


def ev_news_web(ctx: Context) -> Evidence:
    last = ctx.news.last_searched(ctx.symbol)
    fresh = last and datetime.now(timezone.utc) - last < timedelta(days=WEB_SEARCH_FRESH_DAYS)
    if not fresh:
        name = ctx.info.get("shortName") or ctx.symbol
        return Evidence("news_web", "needs_agent", None, {"queries": [
            f"{name} ({ctx.symbol}) stock news past two weeks",
            f"{ctx.symbol} analyst upgrade downgrade price target this month",
            f"{name} catalyst risk lawsuit guidance {date.today().year}",
        ], "then": f"record_news(items=[...], searched_symbols=['{ctx.symbol}'])"})
    w = ctx.news.window(ctx.symbol, 14, include_market=False)
    read = [i for i in w["items"] if i.get("tagged_by") == "agent"]
    net = sum({"bullish": 1, "bearish": -1}.get(i["sentiment"], 0) * {"low": 1, "medium": 2, "high": 3}[i["impact"]]
              for i in read)
    return Evidence("news_web", "ok", _tanh(net, 4), {"stories_read": len(read),
                                                      "latest": [f"{i['sentiment']}: {i['title']}" for i in read[:5]]})


def ev_weekly_trend(ctx: Context) -> Evidence:
    df = tech.load_bars(ctx.symbol, "5y")
    wk = df["Close"].resample("W-FRI").last().dropna()
    if len(wk) < 41:
        return Evidence("weekly_trend", "ok", 0.0, {"note": "under 40 weeks of history"})
    c, s10, s40 = wk.iloc[-1], wk.rolling(10).mean().iloc[-1], wk.rolling(40).mean().iloc[-1]
    score = (np.sign(c - s10) + np.sign(c - s40) + np.sign(s10 - s40)) / 3
    return Evidence("weekly_trend", "ok", float(score), {"above_10w": bool(c > s10), "above_40w": bool(c > s40)})


def ev_news_30d(ctx: Context) -> Evidence:
    w = ctx.news.window(ctx.symbol, 30, include_market=False)
    return Evidence("news_30d", "ok", _news_score(w, ctx.symbol), {"items_30d": w["count"]})


def ev_sector_trend(ctx: Context) -> Evidence:
    etf = _sector_etf(ctx)
    if not etf:
        return Evidence("sector_trend", "ok", 0.0, {})
    t = market.trend(etf)
    score = (int(bool(t["above_50d"])) + int(bool(t["above_200d"]))) - 1
    return Evidence("sector_trend", "ok", float(score), {"etf": etf, "above_50d": t["above_50d"],
                                                        "above_200d": t["above_200d"]})


COLLECTORS: dict[str, Callable[[Context], Evidence]] = {
    "technicals": ev_technicals, "regime": ev_regime, "sector": ev_sector, "earnings": ev_earnings,
    "fundamentals": ev_fundamentals, "analysts": ev_analysts, "insiders": ev_insiders,
    "funds_13f": ev_funds_13f, "news_yahoo": ev_news_yahoo, "news_web": ev_news_web,
    "weekly_trend": ev_weekly_trend, "news_30d": ev_news_30d, "sector_trend": ev_sector_trend,
}


# ---- confidence ---------------------------------------------------------------

def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def confidence(evidence: dict[str, Evidence], horizon: str, category_weights: dict[str, float]) -> dict:
    tech_ev = evidence.get("technicals")
    if not tech_ev or tech_ev.status != "ok":
        return {"confidence": None, "parts": {}}
    p0 = tech_ev.detail["calibrated_probability"]
    z = _logit(p0)
    parts = {"technicals (calibrated)": round(p0, 4)}
    total = 0.0
    for name, ev in evidence.items():
        if name == "technicals" or ev.status != "ok" or ev.score is None:
            continue
        # weighted by its kind (trade reviews) and by its own record in the training loop
        trust = category_weights.get(ev.category, 1.0) * category_weights.get(name, 1.0)
        nudge = BETA * trust * max(-1.0, min(1.0, ev.score))
        total += nudge
        parts[name] = round(nudge, 3)
    capped = max(-TOTAL_NUDGE_CAP, min(TOTAL_NUDGE_CAP, total))
    if capped != total:
        parts["other evidence capped at"] = round(capped, 3)
    z += capped
    earn = evidence.get("earnings")
    # Only short calls: a 10-day backtest window rarely holds an earnings report, so one inside
    # it is a risk the calibration has not priced. Longer windows almost always contain one.
    if horizon == "short" and earn and earn.status == "ok" and earn.detail.get("inside_horizon"):
        z *= EARNINGS_SHRINK
        parts["earnings inside horizon"] = f"x{EARNINGS_SHRINK}"
    p = 1 / (1 + math.exp(-z))
    return {"confidence": round(min(p, MAX_CONFIDENCE), 4), "parts": parts}


# ---- the loop -----------------------------------------------------------------

def _expected_value(evidence: dict[str, Evidence], p: float) -> float:
    """Expected return in % if a loss goes all the way to the stop (the cautious case):
    p x reward - (1 - p) x risk."""
    lv = evidence["technicals"].detail.get("levels") or {}
    if not lv.get("reward_pct") or not lv.get("risk_pct"):
        return 0.0
    return p * lv["reward_pct"] - (1 - p) * lv["risk_pct"]


def _best_case(evidence: dict[str, Evidence], pending: list[str], horizon: str, cw: dict) -> float:
    """Confidence if every pending piece came back as bullish as possible."""
    hypo = dict(evidence)
    for n in pending:
        hypo[n] = Evidence(n, "ok", 1.0)
    return confidence(hypo, horizon, cw)["confidence"] or 0.0


def run(symbol: str, horizon: str, params: dict | None = None, stop_pct: float | None = None,
        category_weights: dict[str, float] | None = None, news: NewsStore | None = None,
        save: bool = True) -> dict:
    if horizon not in REQUIRED:
        raise ValueError("horizon must be short, medium or long")
    symbol = data.check_symbol(symbol)
    all_params = params or backtest.load_params()
    if not all_params or horizon not in all_params.get("horizons", {}):
        raise ValueError("No eval-loop results yet: run  python -m forecaster.cli eval  first")
    hp = all_params["horizons"][horizon]
    if stop_pct is None:
        stop_pct = all_params.get("stop_pct", 20.0)
    bar = hp["trade_threshold"]
    validated = bool(hp["met"])
    ctx = Context(symbol, horizon, hp, stop_pct, news=news or NewsStore())
    try:
        ctx.info = data._info(data.ticker(symbol))
    except Exception:
        ctx.info = {}
    cw = category_weights or {}

    wanted = list(REQUIRED[horizon])
    evidence: dict[str, Evidence] = {}
    rounds, status, conf = [], "pass", {"confidence": None, "parts": {}}
    deepened = False
    for rnd in range(1, MAX_ROUNDS + 1):
        fetched = []
        for name in wanted:
            if name in evidence and evidence[name].status == "ok":
                continue
            try:
                evidence[name] = COLLECTORS[name](ctx)
            except Exception as e:
                evidence[name] = Evidence(name, "failed", error=f"{type(e).__name__}: {e}")
            fetched.append(f"{name}:{evidence[name].status}")
        conf = confidence(evidence, horizon, cw)
        c = conf["confidence"]
        tev = evidence.get("technicals")
        ms = tev.detail.get("market_state") if tev and tev.status == "ok" else None
        if ms:
            bar = ms["trade_bar"]
        missing = [n for n in REQUIRED[horizon] if evidence.get(n) is None or evidence[n].status != "ok"]
        needs_agent = [n for n in missing if evidence[n].status == "needs_agent"]
        failed = [n for n in missing if evidence[n].status == "failed"]
        if c is None:
            status = "insufficient_data"
        elif failed:
            # transient failures get another go; after that, no call on missing evidence
            status = "retry" if rnd < MAX_ROUNDS else "insufficient_data"
        elif needs_agent and ((best := _best_case(evidence, needs_agent, horizon, cw)) < bar
                              or _expected_value(evidence, best) <= 0):
            status = "pass"                                    # even glowing news could not make it worth taking
        elif needs_agent:
            status = "needs_agent"
        elif c >= bar and _expected_value(evidence, c) <= 0:
            status = "pass"                                    # likely to win, but not worth the risk
        elif c >= bar:
            status = "trade" if validated and (not ms or ms["status"] == "ok") else "watch"
        elif c >= bar - GREY_ZONE and not deepened:
            status = "deepen"
        else:
            status = "pass"
        rounds.append({"round": rnd, "fetched": fetched, "confidence": c, "decision": status})
        if status == "deepen":
            wanted += DEEPEN
            deepened = True
            continue
        if status != "retry":
            break

    tech_ev = evidence.get("technicals")
    levels = tech_ev.detail.get("levels") if tech_ev and tech_ev.status == "ok" else None
    out = {
        "symbol": symbol, "horizon": horizon, "as_of": date.today().isoformat(), "status": status,
        "confidence": conf["confidence"], "trade_bar": bar, "horizon_validated": validated,
        "validation": hp["test_high_confidence"], "confidence_parts": conf["parts"],
        "levels": levels, "rounds": rounds,
        "expected_value_pct": round(_expected_value(evidence, conf["confidence"]), 2)
        if conf["confidence"] is not None and levels else None,
        "needs_agent": ({n: evidence[n].detail for n in evidence if evidence[n].status == "needs_agent"} or None)
        if status == "needs_agent" else None,
        "failed": {n: evidence[n].error for n in evidence if evidence[n].status == "failed"} or None,
        "evidence": {n: {"category": e.category, "score": e.score, **e.detail}
                     for n, e in evidence.items() if e.status == "ok"},
        "market_state": ms,
        "note": _note(status, validated, bar, ms),
    }
    if save:
        DOSSIER_DIR.mkdir(parents=True, exist_ok=True)
        (DOSSIER_DIR / f"{symbol}_{horizon}_{out['as_of']}.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def _note(status: str, validated: bool, bar: float, ms: dict | None = None) -> str:
    why = ("this horizon failed its backtest" if not validated else
           f"the model {({'blocked': 'lost money', 'no_edge': 'picked no better than buying anything'}).get(ms['status'] if ms else '', 'was never properly tested')} "
           f"in today's market state ({ms['name'] if ms else '?'})")
    return {
        "trade": f"All required evidence is in and confidence clears the tested {bar:.0%} bar"
                 + (f" for a {ms['name']} market." if ms else "."),
        "watch": f"Clears {bar:.0%}, but {why}: treat as a watch item, not a trade.",
        "needs_agent": "Web-search the queries, record_news(..., searched_symbols=[symbol]), then run again.",
        "pass": f"No trade: confidence below {bar:.0%} with all evidence in, no news could lift it, "
                "or the target pays too little for the stop (expected value at or below zero).",
        "insufficient_data": "Required evidence could not be fetched; no call.",
        "retry": "Some sources failed twice; no call.",
        "deepen": "Ran out of rounds while deepening.",
    }.get(status, "")
