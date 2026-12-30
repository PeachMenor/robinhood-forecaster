"""Technical indicators, support and resistance, and trade levels, from daily OHLC bars.

Everything is computed for every bar at once, using only data up to that bar, so the same
code serves the live forecast (last bar) and the backtest (every bar, no look-ahead).

Signals are scores from -1 (bearish) to +1 (bullish):
  trend        price against its 50- and 200-day averages, and the 50 against the 200
  momentum     3-month return and the MACD histogram
  rsi          14-day RSI zones: oversold bounce, momentum zone, overbought
  room         room to the nearest resistance against distance to the nearest support (in ATRs)
  rel_strength 3-month return against SPY
  regime       SPY trend and VIX level (the whole market's mood)
  vol_regime   the stock's 20-day volatility against its own 1-year median (calmer than usual = +)
  vix_trend    VIX against its 20-day average (fear rising = -)

Candlestick patterns (candles.py) were tested as a ninth signal in December 2026 and did not
improve the trades picked out of sample, so they are shown beside a call but not scored.

Every sample also gets a market state, so the eval loop can check the model in each kind
of market and calibrate for the one we are in now:
  uptrend / downtrend   SPY above or below its 200-day average
  calm / volatile       VIX under or at least 20
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from ..yfinance_mcp import data

SIGNALS = ["trend", "momentum", "rsi", "room", "rel_strength", "regime", "vol_regime", "vix_trend"]
STATES = ["uptrend_calm", "uptrend_volatile", "downtrend_calm", "downtrend_volatile"]
VIX_VOLATILE = 20.0
ATR_STOP_MULT = 2.0       # "atr" stop: 2 x the typical move for the horizon (never wider than stop_pct)
HORIZON_BARS = {"short": 10, "medium": 60, "long": 130}   # trading days held
PIVOT_WINDOW = 5          # a swing high/low is the extreme of 5 bars on each side
LEVEL_LOOKBACK = 250      # swing levels from the last year
_BARS_CACHE: dict[tuple, tuple[float, pd.DataFrame]] = {}


def load_bars(symbol: str, period: str = "5y") -> pd.DataFrame:
    """Daily adjusted OHLCV from Yahoo, cached for 10 minutes."""
    key = (symbol.upper(), period)
    hit = _BARS_CACHE.get(key)
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    df = data.ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"No price history for {symbol}")
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    _BARS_CACHE[key] = (time.time(), df)
    return df


# ---- indicators -------------------------------------------------------------

def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    out = pd.DataFrame(index=df.index)
    out["close"] = c
    out["sma20"], out["sma50"], out["sma200"] = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    out["macd"], out["macd_signal"] = macd, macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["rsi14"] = rsi(c)
    out["atr14"] = atr(df)
    out["ret63"] = c / c.shift(63) - 1
    out["high52"] = df["High"].rolling(252, min_periods=60).max()
    out["low52"] = df["Low"].rolling(252, min_periods=60).min()
    lr = np.log(c).diff()
    out["vol20"] = lr.rolling(20).std() * math.sqrt(252)
    out["vol_ratio"] = out["vol20"] / out["vol20"].rolling(252, min_periods=60).median()
    return out


def swing_points(df: pd.DataFrame, w: int = PIVOT_WINDOW) -> tuple[pd.Series, pd.Series]:
    """Swing highs and lows. A swing at bar i is only known at bar i + w, so the series
    are shifted by w: the value at bar t is a level that was confirmed by bar t."""
    hi, lo = df["High"], df["Low"]
    is_hi = hi == hi.rolling(2 * w + 1, center=True).max()
    is_lo = lo == lo.rolling(2 * w + 1, center=True).min()
    return hi.where(is_hi).shift(w), lo.where(is_lo).shift(w)


def levels_at(swing_hi: np.ndarray, swing_lo: np.ndarray, t: int, price: float, atr_v: float,
              lookback: int = LEVEL_LOOKBACK) -> tuple[list[float], list[float]]:
    """Resistance levels above and support levels below `price`, known at bar t, nearest first.
    Levels within half an ATR of each other are merged."""
    s = max(0, t - lookback)
    highs = swing_hi[s:t + 1]
    lows = swing_lo[s:t + 1]
    pts = np.concatenate([highs[~np.isnan(highs)], lows[~np.isnan(lows)]])
    res = sorted(p for p in pts if p > price)
    sup = sorted((p for p in pts if p < price), reverse=True)
    return _merge(res, atr_v * 0.5), _merge(sup, atr_v * 0.5)


def _merge(levels: list[float], tol: float) -> list[float]:
    out: list[float] = []
    for p in levels:
        if not out or abs(p - out[-1]) > tol:
            out.append(p)
    return out


def weekly_pivots(df: pd.DataFrame) -> dict:
    """Classic floor-trader pivots from the last complete week."""
    wk = df.resample("W-FRI").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(wk) < 2:
        return {}
    h, l, c = wk.iloc[-2][["High", "Low", "Close"]]
    p = (h + l + c) / 3
    return {k: round(float(v), 2) for k, v in
            {"P": p, "R1": 2 * p - l, "S1": 2 * p - h, "R2": p + (h - l), "S2": p - (h - l)}.items()}


# ---- signals ----------------------------------------------------------------

def _sign(x):
    return np.sign(np.nan_to_num(x))


def signal_frame(df: pd.DataFrame, spy: pd.DataFrame | None = None, vix: pd.Series | None = None) -> pd.DataFrame:
    """One row per bar with every signal in -1..1 plus the inputs Layer 3 shows the user."""
    ind = indicators(df)
    c = ind["close"]
    sig = pd.DataFrame(index=df.index)
    sig["trend"] = (_sign(c - ind["sma50"]) + _sign(c - ind["sma200"]) + _sign(ind["sma50"] - ind["sma200"])) / 3
    sig["momentum"] = 0.5 * np.tanh(ind["ret63"].fillna(0) / 0.15) + 0.5 * _sign(ind["macd_hist"])
    r = ind["rsi14"]
    sig["rsi"] = np.select([r < 30, r < 45, r < 55, r < 70], [0.6, -0.2, 0.0, 0.3], default=-0.4)

    hi, lo = swing_points(df)
    hv, lv = hi.to_numpy(), lo.to_numpy()
    room = np.zeros(len(df))
    near_res = np.full(len(df), np.nan)
    near_sup = np.full(len(df), np.nan)
    closes, atrs = c.to_numpy(), ind["atr14"].to_numpy()
    for t in range(len(df)):
        if np.isnan(atrs[t]) or atrs[t] <= 0:
            continue
        res, sup = levels_at(hv, lv, t, closes[t], atrs[t])
        if res:
            near_res[t] = res[0]
        if sup:
            near_sup[t] = sup[0]
        dr = (res[0] - closes[t]) / atrs[t] if res else 6.0      # no resistance: open sky
        ds = (closes[t] - sup[0]) / atrs[t] if sup else 6.0
        room[t] = (dr - ds) / (dr + ds) if dr + ds else 0.0
    sig["room"] = room
    sig["near_resistance"], sig["near_support"] = near_res, near_sup

    if spy is not None:
        sc = spy["Close"].reindex(df.index).ffill()
        spy_ret = sc / sc.shift(63) - 1
        sig["rel_strength"] = np.tanh((ind["ret63"] - spy_ret).fillna(0) / 0.10)
        spy_trend = (_sign(sc - sc.rolling(50).mean()) + _sign(sc - sc.rolling(200).mean())) / 2
        v = vix.reindex(df.index).ffill() if vix is not None else pd.Series(20.0, index=df.index)
        vix_score = np.select([v < 16, v < 20, v < 25, v < 30], [1.0, 0.5, 0.0, -0.5], default=-1.0)
        sig["regime"] = (spy_trend + vix_score) / 2
        sig["vix_trend"] = -np.tanh((v / v.rolling(20).mean() - 1).fillna(0) / 0.15)
    else:
        sig["rel_strength"] = 0.0
        sig["regime"] = 0.0
        sig["vix_trend"] = 0.0
    vr = ind["vol_ratio"]
    sig["vol_regime"] = -np.tanh(np.log(vr.where(vr > 0)).fillna(0) / 0.5)    # flat price: no volatility read
    for col in ["close", "atr14", "rsi14", "sma50", "sma200", "macd_hist", "ret63", "high52", "low52",
                "vol20", "vol_ratio"]:
        sig[col] = ind[col]
    return sig


def market_states(index: pd.DatetimeIndex, spy: pd.DataFrame | None, vix: pd.Series | None) -> np.ndarray:
    """The market state on each date, from data up to that date: SPY above or below its
    200-day average, and VIX under or at least VIX_VOLATILE."""
    if spy is not None:
        sc = spy["Close"]
        up = (sc > sc.rolling(200).mean()).reindex(index).ffill().fillna(False).to_numpy(dtype=bool)
    else:
        up = np.ones(len(index), dtype=bool)
    v = vix.reindex(index).ffill().fillna(18.0).to_numpy() if vix is not None else np.full(len(index), 18.0)
    return np.char.add(np.where(up, "uptrend_", "downtrend_"), np.where(v >= VIX_VOLATILE, "volatile", "calm"))


def net_score(row, weights: dict[str, float]) -> float:
    """Weighted mean of the signals, -1..1. Weights may be negative (a signal that works in reverse).
    Signals a weight set does not mention (older saved models) count as zero."""
    total = sum(abs(w) for w in weights.values()) or 1.0
    return float(sum(w * float(row[k]) for k, w in weights.items() if k in row)) / total


# ---- trade levels -----------------------------------------------------------

def trade_levels(entry: float, atr_v: float, direction: str, horizon: str, stop_pct: float,
                 resistances: list[float], supports: list[float], target_scale: float = 1.0,
                 stop_mode: str = "fixed") -> dict:
    """Entry, target and stop for a call.

    Target: the nearest resistance (support, for a down call) at least one ATR away and
    reachable in the horizon (within 2 x ATR x sqrt(days)); if there is none, the typical
    move for the horizon (ATR x sqrt(days)).
    Stop: stop_mode "fixed" puts it stop_pct from entry (the profile's rule). "support" puts
    it just beyond the nearest support (resistance) when that is closer, which loses less per
    stop but gets stopped out by noise more often. "atr" sizes it to the stock's volatility:
    ATR_STOP_MULT x the typical move for the horizon, so a calm stock gets a tighter stop and
    a wild one keeps the full stop_pct. Never wider than stop_pct.
    """
    days = HORIZON_BARS[horizon]
    reach = atr_v * math.sqrt(days) * target_scale
    up = direction == "up"
    sign = 1 if up else -1
    candidates = resistances if up else supports
    target, basis = None, "typical move (ATR x sqrt(days))"
    for lvl in candidates:
        dist = abs(lvl - entry)
        if atr_v <= dist <= 2 * reach:
            target, basis = lvl, "resistance" if up else "support"
            break
    if target is None:
        target = entry + sign * reach
    widest = entry * (1 - sign * stop_pct / 100)
    guards = supports if up else resistances
    stop, stop_basis = widest, f"{stop_pct:g}% from entry"
    if guards and stop_mode == "support":
        level_stop = guards[0] - sign * 0.5 * atr_v
        if (up and level_stop > widest) or (not up and level_stop < widest):
            stop, stop_basis = level_stop, ("below support" if up else "above resistance")
    elif stop_mode == "atr":
        vol_stop = entry - sign * ATR_STOP_MULT * atr_v * math.sqrt(days)
        if (up and vol_stop > widest) or (not up and vol_stop < widest):
            stop, stop_basis = vol_stop, f"{ATR_STOP_MULT:g} x typical move (volatility)"
    target, stop, entry = float(target), float(stop), float(entry)
    reward, risk = abs(target - entry), abs(entry - stop)
    return {"entry": round(entry, 2), "target": round(target, 2), "stop": round(stop, 2),
            "target_basis": basis, "stop_basis": stop_basis,
            "reward_pct": round(reward / entry * 100, 2), "risk_pct": round(risk / entry * 100, 2),
            "reward_risk": round(reward / risk, 2) if risk else None}


def simulate(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, t: int, days: int,
             direction: str, target: float, stop: float) -> tuple[str, float] | None:
    """Walk forward from bar t. Returns (exit_reason, return %) or None if not enough bars.
    A bar that touches both levels counts as the stop (the worse case)."""
    if t + days >= len(closes):
        return None
    entry = closes[t]
    up = direction == "up"
    for k in range(t + 1, t + days + 1):
        if (up and lows[k] <= stop) or (not up and highs[k] >= stop):
            px = min(stop, highs[k]) if up else max(stop, lows[k])
            return "hit_stop", ((px / entry - 1) if up else (1 - px / entry)) * 100
        if (up and highs[k] >= target) or (not up and lows[k] <= target):
            return "hit_target", ((target / entry - 1) if up else (1 - target / entry)) * 100
    px = closes[t + days]
    return "expired", ((px / entry - 1) if up else (1 - px / entry)) * 100
