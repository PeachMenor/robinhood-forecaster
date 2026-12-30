"""Candlestick patterns (price action), detected on every bar with data up to that bar only.

Each pattern has a textbook direction: +1 bullish, -1 bearish. Most are reversal patterns, so
they only count after a move in the other direction: a hammer after a fall is bullish, the same
shape after a rise is a hanging man and bearish. The textbook direction is a theory, not a
finding: `study` measures what each pattern was actually followed by.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PATTERNS: dict[str, int] = {
    "hammer": 1, "inverted_hammer": 1, "bullish_engulfing": 1, "bullish_harami": 1, "piercing_line": 1,
    "morning_star": 1, "three_white_soldiers": 1, "tweezer_bottom": 1, "bullish_marubozu": 1, "three_rivers": 1,
    "hanging_man": -1, "shooting_star": -1, "bearish_engulfing": -1, "bearish_harami": -1, "dark_cloud_cover": -1,
    "evening_star": -1, "three_black_crows": -1, "tweezer_top": -1, "bearish_marubozu": -1, "three_mountains": -1,
}
# How strong the textbooks call each one: 3-bar and multi-peak patterns over 2-bar over 1-bar.
STRENGTH = {n: 0.5 for n in PATTERNS} | {
    n: 0.75 for n in ("bullish_engulfing", "bearish_engulfing", "piercing_line", "dark_cloud_cover")} | {
    n: 1.0 for n in ("morning_star", "evening_star", "three_white_soldiers", "three_black_crows",
                     "three_mountains", "three_rivers")}
TREND_BARS = 10
FADE = (1.0, 0.67, 0.33)      # a pattern counts for three bars, fading


def detect(df: pd.DataFrame, trend_bars: int = TREND_BARS) -> pd.DataFrame:
    """One True/False column per pattern. A pattern is marked on the bar that completes it."""
    o, h, l, c = (df[k].astype(float) for k in ("Open", "High", "Low", "Close"))
    rng = (h - l).where(h > l)
    body = (c - o).abs()
    top, bot = np.maximum(o, c), np.minimum(o, c)
    upper, lower = h - top, bot - l
    avg = body.rolling(14, min_periods=5).mean().shift(1)
    atr = rng.rolling(14, min_periods=5).mean().shift(1)
    green, red = c > o, c < o
    big, small = body > avg, body < 0.5 * avg
    sma = c.rolling(trend_bars).mean()
    down, up = (c < sma), (c > sma)

    def ago(s, k):
        s = s.shift(k)
        return s.eq(True) if s.dtype in (object, bool) else s
    fell1, rose1 = ago(down, 1), ago(up, 1)          # trend before a one-bar pattern
    fell2, rose2 = ago(down, 2), ago(up, 2)          # ... a two-bar pattern
    fell3, rose3 = ago(down, 3), ago(up, 3)          # ... a three-bar pattern

    long_lower = (lower >= 2 * body) & (upper <= 0.15 * rng) & (body > 0.05 * rng)
    long_upper = (upper >= 2 * body) & (lower <= 0.15 * rng) & (body > 0.05 * rng)
    full = (body >= 0.9 * rng) & (body > 1.2 * avg)
    p = {
        "hammer": long_lower & fell1, "hanging_man": long_lower & rose1,
        "inverted_hammer": long_upper & fell1, "shooting_star": long_upper & rose1,
        "bullish_marubozu": full & green, "bearish_marubozu": full & red,
    }
    o1, c1, h1, l1 = o.shift(1), c.shift(1), h.shift(1), l.shift(1)
    g1, r1, big1 = ago(green, 1), ago(red, 1), ago(big, 1)
    mid1 = (o1 + c1) / 2
    p["bullish_engulfing"] = r1 & green & (c >= o1) & (o <= c1) & (body > body.shift(1)) & fell2
    p["bearish_engulfing"] = g1 & red & (o >= c1) & (c <= o1) & (body > body.shift(1)) & rose2
    p["bullish_harami"] = r1 & big1 & green & (top < o1) & (bot > c1) & fell2
    p["bearish_harami"] = g1 & big1 & red & (top < c1) & (bot > o1) & rose2
    p["piercing_line"] = r1 & big1 & green & (o < c1) & (c > mid1) & (c < o1) & fell2
    p["dark_cloud_cover"] = g1 & big1 & red & (o > c1) & (c < mid1) & (c > o1) & rose2
    p["tweezer_bottom"] = r1 & green & ((l - l1).abs() < 0.05 * atr) & fell2
    p["tweezer_top"] = g1 & red & ((h - h1).abs() < 0.05 * atr) & rose2
    # Star: a big bar, a small body beyond it, then a big bar back past the first one's middle.
    mid2 = (o.shift(2) + c.shift(2)) / 2
    p["morning_star"] = (ago(red, 2) & ago(big, 2) & ago(small, 1) & (top.shift(1) <= mid2) & green
                         & (body > 0.7 * avg) & (c > mid2) & fell3)
    p["evening_star"] = (ago(green, 2) & ago(big, 2) & ago(small, 1) & (bot.shift(1) >= mid2) & red
                         & (body > 0.7 * avg) & (c < mid2) & rose3)
    solid = body > 0.6 * rng
    three = solid & ago(solid, 1) & ago(solid, 2) & (body > 0.7 * avg)
    p["three_white_soldiers"] = three & green & g1 & ago(green, 2) & (c > c1) & (c1 > c.shift(2)) & (
        o > o1) & (o < c1) & fell3
    p["three_black_crows"] = three & red & r1 & ago(red, 2) & (c < c1) & (c1 < c.shift(2)) & (
        o < o1) & (o > c1) & rose3
    p["three_mountains"], p["three_rivers"] = _three_peaks(h, l, c, atr)
    return pd.DataFrame({k: v.fillna(False).astype(bool) for k, v in p.items()}, index=df.index)[list(PATTERNS)]


def _three_peaks(h, l, c, atr, w: int = 3, within: int = 80) -> tuple[pd.Series, pd.Series]:
    """Three peaks at about the same height, then a close below the valleys between them
    (three mountains, a triple top). Three rivers is the mirror image. A peak needs w bars
    after it to be known, so it is only used from then on."""
    H, L, C, A = (x.to_numpy() for x in (h, l, c, atr))
    top, bottom = np.zeros(len(C), bool), np.zeros(len(C), bool)
    peaks: list[int] = []
    dips: list[int] = []
    for t in range(2 * w, len(C)):
        k = t - w
        if H[k] == H[k - w:t + 1].max():
            peaks.append(k)
        if L[k] == L[k - w:t + 1].min():
            dips.append(k)
        if not A[t] > 0:
            continue
        if len(peaks) >= 3 and t - peaks[-3] <= within and np.ptp(H[peaks[-3:]]) <= A[t]:
            neck = L[peaks[-3]:peaks[-1] + 1].min()
            top[t] = C[t] < neck <= C[t - 1]
        if len(dips) >= 3 and t - dips[-3] <= within and np.ptp(L[dips[-3:]]) <= A[t]:
            neck = H[dips[-3]:dips[-1] + 1].max()
            bottom[t] = C[t] > neck >= C[t - 1]
    return pd.Series(top, h.index), pd.Series(bottom, h.index)


def score(df: pd.DataFrame, weights: dict[str, float] | None = None, trend_bars: int = TREND_BARS) -> pd.Series:
    """Price-action signal, -1..1: the patterns of the last three bars, fading, each in its
    textbook direction and strength unless `weights` gives a signed weight per pattern."""
    w = weights if weights is not None else {n: PATTERNS[n] * STRENGTH[n] for n in PATTERNS}
    raw = detect(df, trend_bars).astype(float) @ pd.Series({n: w.get(n, 0.0) for n in PATTERNS})
    return sum(f * raw.shift(i).fillna(0) for i, f in enumerate(FADE)).clip(-1, 1)


def learned_score(df: pd.DataFrame, ahead: int = 21, prior: int = 100) -> pd.Series:
    """Price-action signal with each pattern's sign and size learned from this chart's own past
    instead of the textbook: at every bar, the average move (in %) that followed earlier sightings
    whose outcome was already known, against an average day, pulled to zero by `prior` sightings."""
    d = detect(df).astype(float)
    fwd = (df["Close"].shift(-ahead) / df["Close"] - 1) * 100
    known = fwd.shift(ahead)                             # what is known at bar t: trades opened at t - ahead
    ex = known - known.expanding(252).mean()
    seen = d.shift(ahead).where(ex.notna(), 0).fillna(0)
    edge = seen.mul(ex.fillna(0), axis=0).cumsum() / (seen.cumsum() + prior)
    return sum(f * (d.shift(i).fillna(0) * edge).sum(axis=1) for i, f in enumerate(FADE))


def recent(df: pd.DataFrame, bars: int = 3) -> list[dict]:
    d = detect(df).tail(bars)
    return [{"date": str(t.date()), "pattern": n, "textbook": "bullish" if PATTERNS[n] > 0 else "bearish"}
            for t, row in d.iterrows() for n in PATTERNS if row[n]]


def study(frames: dict[str, pd.DataFrame], ahead: int = 10) -> list[dict]:
    """What followed each pattern: the return over the next `ahead` bars, in the pattern's
    textbook direction, less a fair comparison. Reversal patterns only appear after a move, so
    comparing them with an average day would credit the candle with what the trend did. The
    comparison is every bar on the same day on the same side of its own trend (for a single
    stock, all its bars on that side). Stocks move together, so results are averaged per week
    first and t counts weeks, not trades."""
    fwd, side = {}, {}
    for s, df in frames.items():
        fwd[s] = (df["Close"].shift(-ahead) / df["Close"] - 1) * 100
        side[s] = (df["Close"] > df["Close"].rolling(TREND_BARS).mean()).shift(3).eq(True)
    F, S = pd.DataFrame(fwd), pd.DataFrame(side).eq(True)
    if len(frames) > 1:
        base = {True: F.where(S).mean(axis=1), False: F.where(~S).mean(axis=1)}
    else:
        base = {True: F.where(S).stack().mean(), False: F.where(~S).stack().mean()}
    rows: dict[str, list] = {n: [] for n in PATTERNS}
    for s, df in frames.items():
        ex = F[s] - pd.Series(np.where(S[s], base[True], base[False]), F.index)
        ex = ex.reindex(df.index)
        d = detect(df)
        for n in PATTERNS:
            rows[n].append(ex[d[n] & ex.notna()])
    out = []
    for n, parts in rows.items():
        x = pd.concat(parts) * PATTERNS[n]
        if len(x) < 2:
            out.append({"pattern": n, "seen": len(x), "weeks": len(x), "edge_pct": None, "worked": None, "t": None})
            continue
        wk = x.groupby(x.index.to_period("W")).mean()
        se = wk.std() / np.sqrt(len(wk)) if len(wk) > 1 else np.nan
        out.append({"pattern": n, "seen": int(len(x)), "weeks": int(len(wk)), "edge_pct": round(float(wk.mean()), 2),
                    "worked": round(float((x > 0).mean()), 3), "t": round(float(wk.mean() / se), 2) if se else None})
    return out
