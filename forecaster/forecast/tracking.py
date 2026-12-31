"""The daily check: did an open call hit its stop or target, and are its reasons holding up?"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from ..knowledge import evidence
from ..memory.forecast_log import ForecastLog, ForecastState, touched_level
from ..yfinance_mcp import data


def bars_since(symbol: str, start: date) -> pd.DataFrame:
    """Daily bars as traded (not dividend-adjusted, so they compare with the logged entry)."""
    df = data.ticker(symbol).history(start=start.isoformat(), interval="1d", auto_adjust=False)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[["Open", "High", "Low", "Close"]].dropna()


def rescore(symbol: str, horizon: str, name: str) -> float | None:
    ctx = evidence.Context(symbol, horizon, {}, 20.0)
    ctx.info = data._info(data.ticker(symbol))
    e = evidence.COLLECTORS[name](ctx)
    return e.score if e.status == "ok" else None


def _verdict(effect: str, score: float | None) -> str:
    if score is None or abs(score) < 0.1:
        return "unclear"
    return "confirmed" if (score > 0) == (effect == "bullish") else "contradicted"


def check(log: ForecastLog, today: date | None = None, bars=bars_since, score=rescore) -> list[dict]:
    today = today or date.today()
    # Stops and targets are read for every open call; reasons only as often as the horizon asks.
    due = {s.forecast.id for s in log.due_for_checkpoint(today) + log.due_for_resolution(today)}
    out = []
    for s in log.open_forecasts():
        fid = s.forecast.id
        if s.forecast.created_on >= today:
            continue
        try:
            out.append(_check_one(log, fid, s, today, bars, score, fid in due))
        except Exception as e:                      # one bad ticker must not stop the rest
            out.append({"id": fid, "ticker": s.forecast.ticker, "result": f"not checked: {e}"})
    return out


def _check_one(log: ForecastLog, fid: str, s: ForecastState, today: date, bars, score, full: bool = True) -> dict:
    fc = s.forecast
    # The last check may have run mid-session, so its day is read again; the entry day is not.
    since = max([c.on for c in s.checkpoints], default=fc.created_on + timedelta(days=1))
    df = bars(fc.ticker, since)
    df = df[(df.index > pd.Timestamp(fc.created_on)) & (df.index <= pd.Timestamp(min(today, fc.target_date)))]
    res = {"id": fid, "ticker": fc.ticker, "horizon": fc.horizon, "instrument": fc.instrument, "mode": fc.mode}
    if df.empty:
        return {**res, "result": "no new prices"}
    for day, b in df.iterrows():                    # in order: the first level touched decides
        if touched_level(fc, float(b["Low"]), float(b["High"])):
            log.add_checkpoint(fid, day.date(), float(b["Close"]), low=float(b["Low"]), high=float(b["High"]))
            done = log.state()[fid]
            return {**res, "result": done.exit_reason, "return_pct": round(done.trade_return_pct, 1)}
    last = float(df["Close"].iloc[-1])
    if not full:
        return {**res, "result": "open"}
    for r in fc.reasons:
        if r.source.startswith("evidence:") and r.source != "evidence:technicals":
            v = score(fc.ticker, fc.horizon, r.source.split(":")[1])
            log.check_reason(fid, r.id, today, _verdict(r.expected_effect, v), f"score now {v}")
        elif r.category == "technical":
            move = last / fc.entry_price - 1
            log.check_reason(fid, r.id, today, _verdict(r.expected_effect, max(-1, min(1, move * 10))),
                             f"price moved {move:+.1%} since entry")
    if today >= fc.target_date:
        done = log.resolve(fid, df.index[-1].date(), last)
        return {**res, "result": "expired", "return_pct": round(done.trade_return_pct or 0, 1)}
    cp = log.add_checkpoint(fid, today, last, low=float(df["Low"].min()), high=float(df["High"].max()))
    return {**res, "result": "open", "return_pct": round(cp.return_pct, 1)}
