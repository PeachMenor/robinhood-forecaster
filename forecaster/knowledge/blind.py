"""Blind monthly-candle forecasts: predict, lock, and only then look.

  lock(symbol, cutoff)    fetches prices up to the cutoff only, tunes on the months before it, and
                          writes the predicted candles with a SHA-256 fingerprint. A lock is never
                          overwritten.
  reveal(symbol, cutoff)  refuses to run without an untouched lock, then fetches what happened and
                          scores it. It also replays the months one at a time, each forecast made
                          with data up to the month before (same settings, nothing re-tuned).

Model: next month's return, in units of recent volatility, from price-action and technical
signals at month end, by ridge regression (which pulls weak signals toward zero). The settings
are the ones with the smallest error on past months, each forecast from earlier months only.
The rival is `drift`: the average past month, with no signals. Signals that cannot beat drift
have not shown they know anything.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import candles, technicals as tech
from ..yfinance_mcp import data

ROOT = Path(__file__).resolve().parent.parent.parent
BLIND_DIR = ROOT / "private" / "knowledge" / "blind"
CANDLES = ["candles_month", "candles_week", "candles_day"]
TECH = ["trend", "momentum", "rsi", "room", "regime", "vol_regime", "vix_trend"]
LEARNED = ["candles_learned"]     # pattern strengths learned from the past, not the textbook
FEATURE_SETS = {"drift": [], "candles": CANDLES, "technicals": TECH, "candles+technicals": CANDLES + TECH,
                "learned_candles": LEARNED}
RIDGE = [10, 30, 100, 300]
VOL_BLEND = [0.0, 0.5, 1.0]       # share of recent volatility against the long-run level
MIN_TRAIN = 120                   # months
BAND = 0.80


def fetch(symbol: str, end: date | None = None) -> pd.DataFrame:
    """Daily bars up to and including `end`. Not dividend-adjusted: adjusting rewrites old prices
    with dividends paid later, which would leak the future."""
    kw = {"end": (end + timedelta(days=1)).isoformat()} if end else {}
    df = data.ticker(symbol).history(start="1993-01-01", interval="1d", auto_adjust=False, **kw)
    if df is None or df.empty:
        raise ValueError(f"No price history for {symbol}")
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    if end and df.index[-1].date() > end:
        raise RuntimeError("data source returned prices after the cutoff")
    return df


def _bars(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    return df.groupby(df.index.to_period(rule)).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})


def table(df: pd.DataFrame, vix: pd.Series | None) -> pd.DataFrame:
    """One row per month: its candle, and the signals known at its last close."""
    m = _bars(df, "M")
    last = df.index.to_series().groupby(df.index.to_period("M")).last()
    sig = tech.signal_frame(df, df, vix)
    out = m.copy()
    for k in TECH:
        out[k] = sig[k].reindex(last.values).to_numpy()
    out["candles_day"] = candles.score(df).reindex(last.values).to_numpy()
    out["candles_learned"] = candles.learned_score(df).reindex(last.values).to_numpy()
    # A week still open at month end is scored on the part already traded.
    wk = _bars(df, "W-FRI")
    done = candles.score(wk)
    vals = []
    for ts in last:
        p = ts.to_period("W-FRI")
        if wk.index[-1] == p or df.index[df.index > ts][0].to_period("W-FRI") != p:
            vals.append(done[p])
        else:
            part = _bars(df[(df.index <= ts) & (df.index > ts - pd.Timedelta(days=400))], "W-FRI")
            vals.append(candles.score(part).iloc[-1])
    out["candles_week"] = vals
    out["candles_month"] = candles.score(m, trend_bars=5)
    lr = np.log(df["Close"]).diff()
    out["vol_now"] = (lr.rolling(20).std() * np.sqrt(21)).reindex(last.values).to_numpy()
    out["vol_long"] = (lr.expanding(252).std() * np.sqrt(21)).reindex(last.values).to_numpy()
    return out[out["vol_long"].notna()]


def _fit_predict(t: pd.DataFrame, i: int, h: int, feats: list[str], lam: float, blend: float,
                 wick_blend: float | None = None) -> dict:
    """Forecast month i + h from rows up to i. Only months already finished at i are used.
    `wick_blend` sizes the highs and lows; without it they use the same volatility as the close."""
    vol = (t["vol_now"] ** blend * t["vol_long"] ** (1 - blend)).to_numpy()
    wb = blend if wick_blend is None else wick_blend
    wv = (t["vol_now"] ** wb * t["vol_long"] ** (1 - wb)).to_numpy()
    c, o = np.log(t["Close"].to_numpy()), np.log(t["Open"].to_numpy())
    hi, lo = np.log(t["High"].to_numpy()), np.log(t["Low"].to_numpy())
    src = np.arange(0, i - h + 1)
    dst = src + h
    start = c[dst - 1]
    y = (c[dst] - start) / vol[src]
    X = t[feats].fillna(0).to_numpy()
    mean = y.mean()
    parts = {}
    z = mean
    fitted = np.full(len(y), mean)
    if feats:
        mu, sd = X[src].mean(0), X[src].std(0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        A = (X[src] - mu) / sd
        b = np.linalg.solve(A.T @ A + lam * np.eye(len(feats)), A.T @ (y - mean))
        now = (X[i] - mu) / sd
        parts = {f: round(float(v * vol[i] * 100), 3) for f, v in zip(feats, b * now)}
        z = mean + float(b @ now)
        fitted = mean + A @ b
    q = np.quantile(y - fitted, [(1 - BAND) / 2, (1 + BAND) / 2])
    up = np.median((hi[dst] - np.maximum(o[dst], c[dst])) / wv[src])
    dn = np.median((np.minimum(o[dst], c[dst]) - lo[dst]) / wv[src])
    gap = np.median((o[dst] - start) / vol[src])
    return {"z": z, "vol": vol[i], "wick_vol": wv[i], "gap": gap, "up": up, "dn": dn, "lo": q[0], "hi": q[1],
            "p_up": float(((y - fitted) + z > 0).mean()), "parts": parts}


def _candle(f: dict, prev_close: float) -> dict:
    v = f["vol"]
    o = prev_close * np.exp(f["gap"] * v)
    c = prev_close * np.exp(f["z"] * v)
    return {"open": round(float(o), 2), "high": round(float(max(o, c) * np.exp(f["up"] * f["wick_vol"])), 2),
            "low": round(float(min(o, c) * np.exp(-f["dn"] * f["wick_vol"])), 2), "close": round(float(c), 2),
            "close_low": round(float(prev_close * np.exp((f["z"] + f["lo"]) * v)), 2),
            "close_high": round(float(prev_close * np.exp((f["z"] + f["hi"]) * v)), 2),
            "p_up": round(f["p_up"], 3), "signals_pct": f["parts"]}


def walk(t: pd.DataFrame, feats: list[str], lam: float, blend: float) -> pd.DataFrame:
    """One-month-ahead forecasts for every past month, each from earlier months only."""
    rows = []
    c = np.log(t["Close"].to_numpy())
    for i in range(MIN_TRAIN, len(t) - 1):
        f = _fit_predict(t, i, 1, feats, lam, blend)
        r = c[i + 1] - c[i]
        rows.append((t.index[i + 1], f["z"] * f["vol"], r, (f["z"] + f["lo"]) * f["vol"] <= r <= (f["z"] + f["hi"]) * f["vol"],
                     f["vol"]))
    return pd.DataFrame(rows, columns=["month", "pred", "actual", "in_band", "vol"]).set_index("month")


def wick_error(t: pd.DataFrame, blend: float, wick_blend: float) -> float:
    """Average miss (%) on past highs and lows, each month forecast from earlier months only."""
    miss = []
    for i in range(MIN_TRAIN, len(t) - 1):
        cd = _candle(_fit_predict(t, i, 1, [], 0, blend, wick_blend), float(t["Close"].iloc[i]))
        a = t.iloc[i + 1]
        miss.append(abs(cd["high"] / a["High"] - 1) + abs(cd["low"] / a["Low"] - 1))
    return float(np.mean(miss) * 50)


def _summary(w: pd.DataFrame) -> dict:
    return {"months": len(w), "colour_right": round(float(((w["pred"] > 0) == (w["actual"] > 0)).mean()), 3),
            "always_green": round(float((w["actual"] > 0).mean()), 3),
            "close_error_pct": round(float((w["pred"] - w["actual"]).abs().mean() * 100), 3),
            "rmse_pct": round(float(np.sqrt(((w["pred"] - w["actual"]) ** 2).mean()) * 100), 4),
            "band_coverage": round(float(w["in_band"].mean()), 3)}


def tune(t: pd.DataFrame) -> dict:
    """Best settings per signal family on past months. Smallest average miss on the close wins."""
    best = {}
    for name, feats in FEATURE_SETS.items():
        for lam in (RIDGE if feats else [0]):
            for blend in VOL_BLEND:
                s = _summary(walk(t, feats, lam, blend))
                if name not in best or s["close_error_pct"] < best[name]["past"]["close_error_pct"]:
                    best[name] = {"ridge": lam, "vol_blend": blend, "past": s}
    blend = best["drift"]["vol_blend"]
    misses = {w: round(wick_error(t, blend, w), 3) for w in VOL_BLEND}
    for b in best.values():
        b["wick_blend"] = min(misses, key=misses.get)
        b["wick_error_pct"] = misses
    return best


def _sha(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def _path(symbol: str, cutoff: date) -> Path:
    return BLIND_DIR / f"{symbol}_{cutoff}.json"


def _forecasts(t: pd.DataFrame, i: int, months: int, best: dict) -> dict:
    out = {}
    for name, b in best.items():
        px, seq = float(t["Close"].iloc[i]), []
        for h in range(1, months + 1):
            cd = _candle(_fit_predict(t, i, h, FEATURE_SETS[name], b["ridge"], b["vol_blend"],
                                      b.get("wick_blend")), px)
            seq.append({"month": str(t.index[i] + h), **cd})
            px = cd["close"]
        out[name] = seq
    return out


def lock(symbol: str, cutoff: date, months: int = 7) -> dict:
    path = _path(symbol, cutoff)
    if path.exists():
        raise ValueError(f"Already locked: {path.name}. A locked forecast is never replaced.")
    df = fetch(symbol, cutoff)
    t = table(df, fetch("^VIX", cutoff)["Close"])
    best = tune(t)
    pick = min((n for n in best if "candles" in n), key=lambda n: best[n]["past"]["close_error_pct"])
    body = {"symbol": symbol, "cutoff": str(cutoff), "last_bar_used": str(df.index[-1].date()),
            "last_close": round(float(df["Close"].iloc[-1]), 2), "made_on": date.today().isoformat(),
            "main": pick, "settings": best, "forecast": _forecasts(t, len(t) - 1, months, best),
            "patterns_seen": {"month": _named(_bars(df, "M"), 5), "week": _named(_bars(df, "W-FRI")),
                              "day": candles.recent(df)}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sha256": _sha(body), **body}, indent=1))
    return json.loads(path.read_text())


def _named(bars: pd.DataFrame, trend_bars: int = candles.TREND_BARS) -> list[str]:
    d = candles.detect(bars, trend_bars).tail(3)
    return [f"{p}: {n}" for p, row in d.iterrows() for n in candles.PATTERNS if row[n]]


def load(symbol: str, cutoff: date) -> dict:
    path = _path(symbol, cutoff)
    if not path.exists():
        raise ValueError("Nothing locked for that date: lock the forecast before looking")
    d = json.loads(path.read_text())
    if _sha({k: v for k, v in d.items() if k != "sha256"}) != d["sha256"]:
        raise ValueError("The locked forecast was changed after it was made")
    return d


def _score(seq: list[dict], actual: pd.DataFrame, starts: list[float]) -> dict:
    rows = []
    for f, s in zip(seq, starts):
        a = actual.loc[pd.Period(f["month"], "M")]
        rows.append({"colour": (f["close"] > f["open"]) == (a["Close"] > a["Open"]), "green": a["Close"] > a["Open"],
                     "close": abs(f["close"] / a["Close"] - 1) * 100, "high": abs(f["high"] / a["High"] - 1) * 100,
                     "low": abs(f["low"] / a["Low"] - 1) * 100, "flat": abs(s / a["Close"] - 1) * 100,
                     "band": f["close_low"] <= a["Close"] <= f["close_high"]})
    r = pd.DataFrame(rows)
    return {"months": len(r), "colour_right": int(r["colour"].sum()), "green_months": int(r["green"].sum()),
            "close_error_pct": round(float(r["close"].mean()), 2), "high_error_pct": round(float(r["high"].mean()), 2),
            "low_error_pct": round(float(r["low"].mean()), 2), "no_change_error_pct": round(float(r["flat"].mean()), 2),
            "in_band": int(r["band"].sum())}


def reveal(symbol: str, cutoff: date, today: date | None = None) -> dict:
    d = load(symbol, cutoff)
    today = today or date.today()
    df = fetch(symbol)
    t = table(df, fetch("^VIX")["Close"])
    actual = _bars(df, "M")
    months = [f["month"] for f in d["forecast"][d["main"]] if pd.Period(f["month"], "M") in actual.index]
    full = [m for m in months if pd.Period(m, "M").end_time.date() < today]
    out = {"locked_sha256": d["sha256"], "main": d["main"], "unfinished": [m for m in months if m not in full],
           "actual": [{"month": m, **{k.lower(): round(float(v), 2) for k, v in actual.loc[pd.Period(m, "M")].items()}}
                      for m in months], "one_shot": {}, "month_by_month": {}}
    prev = [float(actual["Close"].loc[pd.Period(m, "M") - 1]) for m in months]
    for name, seq in d["forecast"].items():
        roll = [_forecasts(t.loc[:pd.Period(m, "M") - 1], len(t.loc[:pd.Period(m, "M") - 1]) - 1, 1,
                           {name: d["settings"][name]})[name][0] for m in months]
        n = len(full)
        out["one_shot"][name] = {"candles": seq[:len(months)], "score": _score(seq[:n], actual, [d["last_close"]] * n)}
        out["month_by_month"][name] = {"candles": roll, "score": _score(roll[:n], actual, prev)}
    return out
