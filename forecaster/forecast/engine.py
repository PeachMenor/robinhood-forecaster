"""One command, every call: evidence -> calls -> mix -> report -> log. Never places an order."""
from __future__ import annotations

import copy
import json
from datetime import date, timedelta
from pathlib import Path

from ..context.constraints import PortfolioState
from ..context.schema import Profile
from ..knowledge import backtest, evidence, market, technicals as tech
from ..memory.feedback import Calibrator, category_weights
from ..memory.forecast_log import Forecast, ForecastLog, Reason
from ..training.model import source_multipliers
from . import blend, options, options_test

FOOTER = "Model forecast, not financial advice."
PAPER_EACH = 2                   # paper calls and puts kept per run
STATUS_ORDER = ["trade", "unfunded", "no_room", "paper", "watch", "needs_agent", "blocked", "insufficient_data", "pass"]


def universe(profile: Profile) -> list[str]:
    names = [s for t in profile.themes for s in market.CORE.get(t, [])]
    return [s for s in dict.fromkeys(names) if s not in profile.excluded_tickers]


# ---- reasons -----------------------------------------------------------------

def _claim(name: str, d: dict) -> str:
    g = d.get
    if name == "technicals":
        return (f"RSI {g('rsi14')}, price {g('price')} against a 50-day average of {g('sma50')} and a 200-day of "
                f"{g('sma200')}; target from {g('levels', {}).get('target_basis')}")
    text = {
        "regime": lambda: f"market is {g('label', '').replace('_', ' ')}, VIX {g('vix')}",
        "sector": lambda: f"{g('sector') or 'sector'} is {g('vs_spy_3m_pct', 0):+}% against SPY over 3 months",
        "earnings": lambda: f"last earnings surprises {g('recent_surprises_pct')}%, next report {g('next')}",
        "fundamentals": lambda: f"revenue growth {g('revenue_growth')}, forward P/E {g('forward_pe')}, margin {g('profit_margin')}",
        "analysts": lambda: f"average analyst target {g('target_upside_pct')}% away",
        "insiders": lambda: f"insiders made {g('buys_90d')} open-market buys and {g('sells_90d')} sales in 90 days",
        "funds_13f": lambda: "; ".join(g("moves") or ["no recent move by the tracked funds"]) + " (weeks old)",
        "news_yahoo": lambda: f"{g('items_14d')} headlines in 14 days",
        "news_web": lambda: "; ".join((g("latest") or ["nothing that matters found"])[:2]),
        "weekly_trend": lambda: f"above the 10-week average: {g('above_10w')}, 40-week: {g('above_40w')}",
    }.get(name)
    return text() if text else name.replace("_", " ")


def _reasons(ev: dict) -> list[dict]:
    out = []
    for name, d in ev.items():
        s = d.get("score")
        if name != "technicals" and (s is None or abs(s) < 0.1):
            continue
        out.append({"category": d["category"], "claim": _claim(name, d), "source": f"evidence:{name}",
                    "expected_effect": "bullish" if name == "technicals" or s > 0 else "bearish",
                    "weight": 1.0 if name == "technicals" else round(0.3 * abs(s), 3)})
    return sorted(out, key=lambda r: -r["weight"])


# ---- calls ---------------------------------------------------------------------

def stock_call(symbol: str, horizon: str, params: dict, profile: Profile, cw: dict, cal: Calibrator,
               run=evidence.run) -> dict:
    d = run(symbol, horizon, params=params, stop_pct=profile.stop_loss_pct,
            category_weights={**cw, **source_multipliers(horizon)})
    base = {"symbol": symbol, "horizon": horizon, "instrument": "stock", "direction": "up", "status": d["status"],
            "note": d["note"]}
    ev = d["evidence"]
    if d["status"] == "insufficient_data" or not d["levels"]:
        return {**base, "status": "insufficient_data"}
    conf = cal.adjust(d["confidence"], horizon)
    t = ev["technicals"]
    return {**base, "raw_confidence": d["confidence"], "confidence": round(conf, 4), "trade_bar": d["trade_bar"],
            "status": "pass" if d["status"] == "trade" and conf < d["trade_bar"] else d["status"],
            "sector": (ev.get("sector") or {}).get("sector") or "unknown", "levels": d["levels"],
            "expected_value_pct": d["expected_value_pct"], "volatility_pct": t["volatility"]["annualised_20d_pct"],
            "volatility_vs_norm": t["volatility"]["vs_own_1y_median"], "market_state": d["market_state"],
            "patterns": t["candles"]["last_3_days"], "reasons": _reasons(ev),
            "searches": (d["needs_agent"] or {}).get("news_web", {}).get("queries")}


def option_calls(symbols: list[str], result: dict, profile: Profile, today: date, quotes: dict | None = None,
                 loader=tech.load_bars, sector_of=None) -> list[dict]:
    """The stocks the up and down models like most, as a bought call or put."""
    spy, vix = loader("SPY", "5y"), loader("^VIX", "5y")["Close"]
    found = []
    for s in symbols:
        try:
            df = loader(s, "5y")
        except ValueError:
            continue
        if len(df) < 260:
            continue
        last = tech.signal_frame(df, spy, vix).iloc[-1]
        if last[tech.SIGNALS].isna().any():
            continue
        over = {k: tech.net_score(last, m["weights"]) - m["cutoff"] for k, m in result["kinds"].items()}
        kind = max(over, key=over.get)
        if over[kind] >= 0:
            found.append((over[kind], kind, s, df, last))
    out = []
    for kind in ("call", "put"):
        for _, _, s, df, last in sorted((f for f in found if f[1] == kind), key=lambda f: -f[0])[:PAPER_EACH]:
            m, up = result["kinds"][kind], kind == "call"
            hv, lv = (x.to_numpy() for x in tech.swing_points(df))
            spot, atr = float(last["close"]), float(last["atr14"])
            res, sup = tech.levels_at(hv, lv, len(df) - 1, spot, atr)
            levels = tech.trade_levels(spot, atr, "up" if up else "down", "short", profile.stop_loss_pct, res, sup,
                                       1.0, "atr")
            q = (quotes or {}).get(s)
            q = q if q and q["kind"] == kind else None
            expiry = date.fromisoformat(q["expiry"]) if q else options.estimate_expiry(today)
            strike = q["strike"] if q else round(spot, 0 if spot >= 25 else 1)
            contract = options.plan(kind, spot, levels["target"], levels["stop"], strike, expiry, today,
                                    iv=float(last["vol20"]) * options.IV_MARKUP, bid=q and q["bid"], ask=q and q["ask"])
            conf = float(backtest.Calibration.from_dict(m["calibration"]).apply(tech.net_score(last, m["weights"])))
            tested = m["by_markup"][str(options.IV_MARKUP)]
            effect = "bullish" if up else "bearish"
            out.append({
                "symbol": s, "horizon": "short", "instrument": kind, "direction": "up" if up else "down",
                "status": "paper", "raw_confidence": round(conf, 4), "confidence": round(conf, 4), "trade_bar": None,
                "sector": (sector_of(s) if sector_of else None) or "unknown", "levels": levels, "option": contract,
                "expected_value_pct": tested["avg_return_pct"], "volatility_pct": round(float(last["vol20"]) * 100, 1),
                "volatility_vs_norm": round(float(last["vol_ratio"]), 2),
                "market_state": {"name": str(tech.market_states(df.index[-1:], spy, vix)[-1])},
                "patterns": _patterns(df),
                "reasons": [{"category": "technical", "expected_effect": effect, "weight": 1.0, "source": "options model",
                             "claim": f"in the top tenth of the {'up' if up else 'down'} model; RSI {last['rsi14']:.0f}, "
                                      f"3-month return {last['ret63'] * 100:+.0f}%"}],
                "note": f"on paper: in the test, {kind}s like this returned {tested['avg_return_pct']:+.1f}% on average "
                        f"and won {tested['win_rate']:.0%} of the time"})
    return out


def _patterns(df):
    from ..knowledge import patterns
    return patterns.recent(df)


def run(profile: Profile, params: dict, options_result: dict | None, states: list, held: PortfolioState,
        symbols: list[str] | None = None, horizons=("short", "medium", "long"), quotes: dict | None = None,
        today: date | None = None, call=stock_call, option=option_calls, log=lambda *_: None) -> dict:
    today = today or date.today()
    symbols = [s.upper() for s in symbols] if symbols else universe(profile)
    cw, cal = category_weights(states), Calibrator().fit(states)
    sl = blend.sleeves(profile, params, options_result, states)
    calls = []
    for h in [h for h in horizons if h != "short"]:
        for s in symbols:
            log(f"{s} {h}")
            calls.append(call(s, h, params, profile, cw, cal))
    if "short" in horizons and options_result:
        from ..yfinance_mcp import data
        calls += option(symbols, options_result, profile, today, quotes,
                        sector_of=lambda s: data._info(data.ticker(s)).get("sector"))
    for c in calls:                             # a stock call in a part with no risk allowed is a watch item
        if c["status"] == "trade" and sl[c["horizon"]].paper:
            c["status"], c["note"] = "watch", "; ".join(sl[c["horizon"]].why)
    live = [c for c in calls if c["status"] in ("trade", "paper")]
    fresh = copy.deepcopy([c for c in live if c["status"] == "trade"])
    model = blend.allocate(fresh, sl, profile, PortfolioState(cash_pct=100.0), today)
    model["calls"] = [{k: c[k] for k in ("symbol", "horizon", "tier", "size_pct")} for c in fresh if c["size_pct"]]
    mix = blend.allocate(live, sl, profile, held, today)
    calls.sort(key=lambda c: (STATUS_ORDER.index(c["status"]), -(c.get("expected_value_pct") or 0)))
    return {"date": today.isoformat(), "calls": calls, "mix": mix, "from_cash": model, "cash_pct": held.cash_pct,
            "sleeves": {h: {"full_pct": s.full_pct, "target_pct": s.target_pct, "factor": s.factor, "why": s.why}
                        for h, s in sl.items()},
            "searches": {c["symbol"]: c["searches"] for c in calls if c["status"] == "needs_agent"}}


# ---- log and report --------------------------------------------------------------

def record(report: dict, log: ForecastLog) -> list[str]:
    """Log trades, unfunded trades (as paper) and paper options. One open forecast per stock,
    horizon and instrument, so running twice does not count a call twice."""
    today = date.fromisoformat(report["date"])
    live = {(s.forecast.ticker, s.forecast.horizon, s.forecast.instrument) for s in log.open_forecasts()}
    made = []
    for c in report["calls"]:
        if c["status"] not in ("trade", "unfunded", "paper") or (c["symbol"], c["horizon"], c["instrument"]) in live:
            continue
        lv, up = c["levels"], c["direction"] == "up"
        lo, hi = (-lv["risk_pct"], lv["reward_pct"]) if up else (-lv["reward_pct"], lv["risk_pct"])
        made.append(log.add_forecast(Forecast(
            ticker=c["symbol"], horizon=c["horizon"], created_on=today,
            target_date=today + timedelta(days=evidence.HORIZON_DAYS[c["horizon"]]), price_at_forecast=lv["entry"],
            direction=c["direction"], move_low_pct=lo, move_high_pct=hi, raw_confidence=c["raw_confidence"],
            confidence=c["confidence"], reasons=[Reason(**r) for r in c["reasons"]], sector=c["sector"],
            entry_price=lv["entry"], target_price=lv["target"], stop_loss_price=lv["stop"],
            mode="trade" if c["status"] == "trade" else "paper", instrument=c["instrument"],
            size_pct=c["size_pct"], option=c.get("option"))))
    return made


LABEL = {"trade": "Trades", "unfunded": "Good calls with no cash to buy them", "no_room": "Clear the bar, but a limit is full",
         "paper": "Paper only: short-term calls and puts", "watch": "Watch", "needs_agent": "Waiting for a news search",
         "blocked": "Blocked by your rules", "insufficient_data": "Not enough data", "pass": "No trade"}


def markdown(r: dict) -> str:
    out = [f"# Forecast {r['date']}", "", "## Risk mix", "", "| Part | Full risk | Allowed now | Why |", "|---|---|---|---|"]
    kind = {"short": "Short: calls and puts", "medium": "Medium: stocks", "long": "Long: stocks"}
    for h, s in r["sleeves"].items():
        out.append(f"| {kind[h]} | {s['full_pct']:g}% | {s['target_pct']:g}% | {'; '.join(s['why']) or 'passed its tests'} |")
    if r["cash_pct"] < 0:
        out += ["", f"Cash is {r['cash_pct']:.0f}% of the portfolio (borrowed on margin), so nothing new can be bought "
                    "without breaking your no-margin rule."]
    out += ["", "Confidence is the chance the trade ends with a gain, whether or not it reaches the target."]
    m = r["from_cash"]
    out += ["", "## The mix if you started from cash", ""]
    if m["calls"]:
        out += ["| Stock | Horizon | Type | Size |", "|---|---|---|---|"]
        out += [f"| {c['symbol']} | {c['horizon']} | {c['tier']} | {c['size_pct']:g}% |" for c in m["calls"]]
        out += [f"| Cash | | | {100 - m['new_money_pct']:g}% |"]
    else:
        out.append("All cash: no call clears its bar today.")
    for st in STATUS_ORDER:
        cs = [c for c in r["calls"] if c["status"] == st]
        if not cs:
            continue
        out += ["", f"## {LABEL[st]}", ""]
        if st in ("pass", "insufficient_data"):
            out.append(", ".join(f"{c['symbol']} {c['horizon']}" + (f" ({c['confidence']:.0%})" if c.get("confidence") else "")
                                 for c in cs))
            continue
        for c in cs:
            lv, ms = c["levels"], c["market_state"] or {}
            out += [f"### {c['symbol']}, {c['horizon']}, {c['instrument']}", "",
                    f"- Confidence {c['confidence']:.0%}" + (f" (bar {c['trade_bar']:.0%})" if c["trade_bar"] else " that the option makes money")
                    + (f", size {c['size_pct']:g}% of the portfolio" if c.get("size_pct") else "") + (f", {c['tier']}" if c.get("tier") else ""),
                    f"- Entry {lv['entry']}, target {lv['target']} ({lv['target_basis']}), stop {lv['stop']} ({lv['stop_basis']})",
                    f"- Reward {lv['reward_pct']}%, risk {lv['risk_pct']}%, needs to win more than "
                    f"{lv['risk_pct'] / (lv['risk_pct'] + lv['reward_pct']):.0%} of the time"]
            o = c.get("option")
            if o:
                out.append(f"- {o['kind'].title()} {o['strike']:g} expiring {o['expiry']}: {o['premium']} a share, "
                           f"{o['cost_per_contract_usd']:g} USD a contract ({'quoted' if o['quoted'] else 'estimated'}); "
                           f"{o['return_at_target_pct']:+}% at the target, {o['return_at_stop_pct']:+}% at the stop, "
                           f"{o['return_if_flat_pct']:+}% if nothing moves" + "".join(f"; {p}" for p in o["problems"]))
            out.append(f"- Market {ms.get('name', '?').replace('_', ' ')}; volatility {c['volatility_pct']}% a year, "
                       f"{c['volatility_vs_norm']}x its norm")
            out += [f"- {x['expected_effect'].title()}: {x['claim']}" for x in c["reasons"][:5]]
            if c["patterns"]:
                out.append("- Patterns (context only): " + ", ".join(f"{p['pattern'].replace('_', ' ')} ({p['textbook']})" for p in c["patterns"][-4:]))
            out += [f"- {x}" for x in [c["note"], *c.get("warnings", []), *c.get("blocks", [])]] + [""]
    return "\n".join(out + ["", FOOTER, ""])


def save(r: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{r['date']}.json").write_text(json.dumps(r, indent=1, default=str))
    p = folder / f"{r['date']}.md"
    p.write_text(markdown(r))
    return p
