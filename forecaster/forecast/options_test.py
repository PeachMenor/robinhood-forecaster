"""Would the short-term model have made money buying calls and puts? Walk-forward, no peeking.

Free historical option prices do not exist, so each option is priced with Black-Scholes from the
stock's own volatility plus a markup, and pays a bid-ask cost. That is an estimate: the verdict
has to hold at a cheaper and at a dearer volatility markup too, not at one lucky setting.

Each week, every stock is scored by an "up" model and a "down" model fitted on earlier data only.
Scores in the best tenth (cut-off also set on earlier data) buy an at-the-money option about 35
days out, sold after 10 trading days. It passes only if it earns money, by more than luck, beats
buying that option on every stock, and does so in most periods.
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np

from ..knowledge import backtest as bt
from ..knowledge import technicals as tech
from . import options

FILE = bt.ROOT / "private" / "memory" / "options_test.json"
MARKUPS = (1.0, options.IV_MARKUP, 1.25)
TOP = 0.10
DAYS = options.IDEAL_DAYS
HOLD_CAL = options.HOLD_BARS * 7 / 5


def _price_v(kind, ratio, days, iv):
    """Black-Scholes for arrays with strike 1."""
    from math import sqrt

    t = days / 365
    sd = iv * sqrt(t)
    d1 = (np.log(ratio) + (options.RATE + iv ** 2 / 2) * t) / sd
    s = 1 if kind == "call" else -1
    return s * (ratio * _ncdf(s * d1) - np.exp(-options.RATE * t) * _ncdf(s * (d1 - sd)))


def _ncdf(x):
    from math import erf, sqrt
    return 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))


def samples(symbols, period="10y", loader=tech.load_bars) -> dict:
    spy, vix = loader("SPY", period), loader("^VIX", period)["Close"]
    h, out = options.HOLD_BARS, {k: [] for k in ("X", "move", "iv0", "iv1", "day", "symbol")}
    for s in symbols:
        df = loader(s, period)
        if len(df) < 300:
            continue
        sig = tech.signal_frame(df, spy, vix)
        r = np.log(df["Close"]).diff()
        vol = np.sqrt((r.rolling(20).var() + r.rolling(252).var()) / 2 * 252).to_numpy()
        X, o, c = sig[tech.SIGNALS].to_numpy(), df["Open"].to_numpy(), df["Close"].to_numpy()
        for t in range(255, len(df) - h, bt.STEP_BARS):
            if np.isnan(X[t]).any() or not vol[t] > 0:
                continue
            out["X"].append(X[t])
            out["move"].append(c[t + h] / o[t + 1])          # bought at the next open
            out["iv0"].append(vol[t])
            out["iv1"].append(vol[t + h])
            out["day"].append(df.index[t].toordinal())
            out["symbol"].append(s)
    return {k: np.array(v) for k, v in out.items()}


def option_returns(s: dict, kind: str, markup: float) -> np.ndarray:
    half = options.SPREAD_PCT / 200
    ones = np.ones(len(s["move"]))
    paid = _price_v(kind, ones, DAYS, s["iv0"] * markup) * (1 + half)
    got = _price_v(kind, s["move"], DAYS - HOLD_CAL, s["iv1"] * markup) * (1 - half)
    return (got / paid - 1) * 100


def _t(x, day):
    wk = day // 7 // 2                                       # two-week blocks: trades overlap that long
    m = np.array([x[wk == w].mean() for w in np.unique(wk)])
    return float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m)))) if len(m) > 2 and m.std() else 0.0


def walk(s: dict, kind: str, trials: int = 150, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Mask of picked samples and the test period each belongs to (-1 = training only)."""
    gain = (s["move"] - 1) * (100 if kind == "call" else -100)
    d = s["day"]
    start = np.quantile(d, 1 - bt.TEST_SHARE)
    bounds = np.quantile(d[d > start], np.linspace(0, 1, bt.FOLDS + 1))
    picked, fold = np.zeros(len(d), bool), np.full(len(d), -1)
    for k in range(bt.FOLDS):
        lo = start if k == 0 else bounds[k]
        train, test = d <= lo - 16, (d > lo) & (d <= bounds[k + 1])
        _, w = bt._search(s["X"][train], gain[train], trials, seed + k)
        cut = np.quantile(bt.raw_scores(s["X"][train], w), 1 - TOP)
        picked[test] = bt.raw_scores(s["X"][test], w) >= cut
        fold[test] = k
    return picked, fold


def judge(s: dict, kind: str, picked: np.ndarray, fold: np.ndarray) -> dict:
    out = {"trades": int(picked.sum()), "by_markup": {}}
    for m in MARKUPS:
        r, test = option_returns(s, kind, m), fold >= 0
        x = r[picked]
        per = [round(float(r[picked & (fold == k)].mean()), 1) if (picked & (fold == k)).any() else None
               for k in range(bt.FOLDS)]
        out["by_markup"][str(m)] = {
            "avg_return_pct": round(float(x.mean()), 1) if len(x) else None, "win_rate": round(float((x > 0).mean()), 3) if len(x) else None,
            "every_stock_avg_pct": round(float(r[test].mean()), 1), "t": round(_t(x, s["day"][picked]), 2) if len(x) else 0.0,
            "by_period": per}
    b = out["by_markup"].values()
    out["passed"] = bool(len(s["move"]) and out["trades"] >= bt.MIN_BUCKET_TRADES and all(
        v["avg_return_pct"] > 0 and v["t"] >= 2 and v["avg_return_pct"] > v["every_stock_avg_pct"]
        and sum((p or -1) > 0 for p in v["by_period"]) >= 3 for v in b))
    return out


def run(symbols=None, trials: int = 150, loader=tech.load_bars) -> dict:
    s = samples(symbols or bt.stages(20)[0]["symbols"], loader=loader)
    out = {"created": date.today().isoformat(), "samples": len(s["move"]), "hold_bars": options.HOLD_BARS,
           "note": "option prices are Black-Scholes estimates from each stock's own volatility", "kinds": {}}
    for kind in ("call", "put"):
        starts = [judge(s, kind, *walk(s, kind, trials, 7 + 1000 * k)) for k in range(3)]
        r = starts[0]
        r["restarts_passed"] = sum(x["passed"] for x in starts)
        r["passed"] = r["restarts_passed"] == len(starts)     # one pass can be luck
        gain = (s["move"] - 1) * (100 if kind == "call" else -100)
        _, w = bt._search(s["X"], gain, trials, 7)            # the live model, after the test has judged the method
        raw = bt.raw_scores(s["X"], w)
        won = option_returns(s, kind, options.IV_MARKUP) > 0
        r.update(weights=w, cutoff=float(np.quantile(raw, 1 - TOP)),
                 calibration=bt.fit_calibration(raw, won).to_dict())
        out["kinds"][kind] = r
    return out


def save(result: dict) -> None:
    FILE.write_text(json.dumps(result, indent=1))


def load() -> dict | None:
    return json.loads(FILE.read_text()) if FILE.exists() else None
