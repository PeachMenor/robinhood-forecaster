"""The pattern library: 61 candlestick patterns (TA-Lib) and 12 chart patterns.

Candlestick rules are TA-Lib's own functions (https://ta-lib.org). Ten chart patterns follow
Lo, Mamaysky and Wang, "Foundations of Technical Analysis" (Journal of Finance, 2000): prices
are smoothed, the peaks and valleys found, and the pattern defined by how they line up. Three
mountains and three rivers are the Japanese triple top and bottom from candles.py.

`meaning` is the textbook reading: 1 bullish, -1 bearish, 0 indecision, None when the pattern
has a bullish and a bearish form (TA-Lib reports which). Every pattern becomes one or two
columns, NAME+ and NAME-, marked on the bar that completes it, using data up to that bar only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import candles

CANDLES: dict[str, tuple[int | None, str]] = {
    "2CROWS": (-1, "after a rise, a gap up closes red twice, the second inside the first big green bar"),
    "3BLACKCROWS": (-1, "three long red bars, each closing lower"),
    "3INSIDE": (None, "a harami confirmed by a third bar closing beyond the first"),
    "3LINESTRIKE": (None, "three bars one way, then one bar that takes back all three"),
    "3OUTSIDE": (None, "an engulfing pair confirmed by a third bar in the same direction"),
    "3STARSINSOUTH": (1, "three shrinking red bars with higher lows: selling dries up"),
    "3WHITESOLDIERS": (1, "three long green bars, each closing higher"),
    "ABANDONEDBABY": (None, "a doji gapped away from the bars on both sides of it"),
    "ADVANCEBLOCK": (-1, "three green bars with shrinking bodies and longer upper wicks"),
    "BELTHOLD": (None, "a long bar that opens at its extreme"),
    "BREAKAWAY": (None, "a gap with the trend, two more bars, then a fifth that closes back in the gap"),
    "CLOSINGMARUBOZU": (None, "a long bar that closes at its extreme"),
    "CONCEALBABYSWALL": (1, "four red bars, the last swallowing the third including wicks"),
    "COUNTERATTACK": (None, "two long opposite bars with the same close"),
    "DARKCLOUDCOVER": (-1, "a red bar opens above a green one and closes below its middle"),
    "DOJI": (0, "open and close almost equal"),
    "DOJISTAR": (None, "a doji gapped away from a long bar"),
    "DRAGONFLYDOJI": (1, "a doji at the top of a long lower wick"),
    "ENGULFING": (None, "a body that covers the opposite body before it"),
    "EVENINGDOJISTAR": (-1, "an evening star whose middle bar is a doji"),
    "EVENINGSTAR": (-1, "a big green bar, a small body above it, a red bar back into the first"),
    "GAPSIDESIDEWHITE": (None, "a gap followed by two similar green bars side by side"),
    "GRAVESTONEDOJI": (-1, "a doji at the bottom of a long upper wick"),
    "HAMMER": (1, "a small body with a long lower wick, near the lows"),
    "HANGINGMAN": (-1, "a small body with a long lower wick, near the highs"),
    "HARAMI": (None, "a small body inside the big opposite body before it"),
    "HARAMICROSS": (None, "a harami whose second bar is a doji"),
    "HIGHWAVE": (0, "a small body with very long wicks both ways"),
    "HIKKAKE": (None, "an inside bar whose breakout fails"),
    "HIKKAKEMOD": (None, "a hikkake with an extra context bar"),
    "HOMINGPIGEON": (1, "a small red bar inside a big red bar"),
    "IDENTICAL3CROWS": (-1, "three red bars, each opening at the last close"),
    "INNECK": (-1, "after a red bar, a green one closes just at its close"),
    "INVERTEDHAMMER": (1, "a small body with a long upper wick after a gap down"),
    "KICKING": (None, "two opposite full bars separated by a gap"),
    "KICKINGBYLENGTH": (None, "kicking, read in the direction of the longer bar"),
    "LADDERBOTTOM": (1, "four falling red bars, then a green bar that opens above the last body"),
    "LONGLEGGEDDOJI": (0, "a doji with long wicks"),
    "LONGLINE": (None, "a long body with short wicks"),
    "MARUBOZU": (None, "a long body with almost no wicks"),
    "MATCHINGLOW": (1, "two red bars with the same close"),
    "MATHOLD": (1, "a pause of small bars held above a big green bar, then a new high"),
    "MORNINGDOJISTAR": (1, "a morning star whose middle bar is a doji"),
    "MORNINGSTAR": (1, "a big red bar, a small body below it, a green bar back into the first"),
    "ONNECK": (-1, "after a red bar, a green one closes only at its low"),
    "PIERCING": (1, "a green bar opens below a red one and closes above its middle"),
    "RICKSHAWMAN": (0, "a long-legged doji with the body in the middle"),
    "RISEFALL3METHODS": (None, "three small bars against the trend, then the trend resumes"),
    "SEPARATINGLINES": (None, "two opposite bars with the same open, the second with the trend"),
    "SHOOTINGSTAR": (-1, "a small body with a long upper wick after a gap up"),
    "SHORTLINE": (0, "a short body with short wicks"),
    "SPINNINGTOP": (0, "a small body with longer wicks"),
    "STALLEDPATTERN": (-1, "two long green bars, then a small one: buying fades"),
    "STICKSANDWICH": (1, "red, green, red, with the two red closes equal"),
    "TAKURI": (1, "a dragonfly doji with a very long lower wick"),
    "TASUKIGAP": (None, "a gap, then an opposite bar that does not close it"),
    "THRUSTING": (-1, "after a red bar, a green one closes below its middle"),
    "TRISTAR": (None, "three doji, the middle one gapped away"),
    "UNIQUE3RIVER": (1, "a red bar, a small red bar with a new low, then a small green bar"),
    "UPSIDEGAP2CROWS": (-1, "a gap up, then two red bars, the second swallowing the first"),
    "XSIDEGAP3METHODS": (None, "a gap with the trend filled by a third, opposite bar"),
}
CHARTS: dict[str, tuple[int, str]] = {
    "HEAD_SHOULDERS": (-1, "three peaks, the middle highest, shoulders and valleys level within 1.5%"),
    "INV_HEAD_SHOULDERS": (1, "the mirror image of head and shoulders"),
    "BROADENING_TOP": (-1, "starts on a peak: higher peaks and lower valleys"),
    "BROADENING_BOTTOM": (1, "starts on a valley: lower valleys and higher peaks"),
    "TRIANGLE_TOP": (-1, "starts on a peak: lower peaks and higher valleys"),
    "TRIANGLE_BOTTOM": (1, "starts on a valley: higher valleys and lower peaks"),
    "RECTANGLE_TOP": (-1, "starts on a peak: peaks level and valleys level within 0.75%"),
    "RECTANGLE_BOTTOM": (1, "starts on a valley: peaks level and valleys level within 0.75%"),
    "DOUBLE_TOP": (-1, "two peaks within 1.5%, at least 22 days apart"),
    "DOUBLE_BOTTOM": (1, "two valleys within 1.5%, at least 22 days apart"),
    "THREE_MOUNTAINS": (-1, "three level peaks, then a close below the valleys between them"),
    "THREE_RIVERS": (1, "three level valleys, then a close above the peaks between them"),
}
WINDOW = 38          # days searched for a chart shape; the last 3 confirm the final turn
CONFIRM = 3
SMOOTH = 1.5         # width of the smoothing kernel in days (Lo et al. fit it per window)


def columns() -> list[str]:
    out = []
    for n, (m, _) in CANDLES.items():
        out += [n + "+", n + "-"] if m is None else [n + ("-" if m < 0 else "+" if m > 0 else "0")]
    return out + [n + ("+" if m > 0 else "-") for n, (m, _) in CHARTS.items()]


def textbook(col: str) -> int:
    return {"+": 1, "-": -1, "0": 0}[col[-1]]


def _level(vals, tol) -> bool:
    a = sum(vals) / len(vals)
    return all(abs(v - a) <= tol * a for v in vals)


def _shapes(e: list[tuple[int, float, int]]) -> list[str]:
    """Patterns formed by alternating turns (position, price, +1 peak / -1 valley)."""
    out = []
    if len(e) >= 5:
        a, b, c, d, f = (x[1] for x in e[-5:])
        top = e[-5][2] > 0
        if top and c > a and c > f and _level((a, f), .015) and _level((b, d), .015):
            out.append("HEAD_SHOULDERS-")
        if not top and c < a and c < f and _level((a, f), .015) and _level((b, d), .015):
            out.append("INV_HEAD_SHOULDERS+")
        if top and a < c < f and b > d:
            out.append("BROADENING_TOP-")
        if not top and a > c > f and b < d:
            out.append("BROADENING_BOTTOM+")
        if top and a > c > f and b < d:
            out.append("TRIANGLE_TOP-")
        if not top and a < c < f and b > d:
            out.append("TRIANGLE_BOTTOM+")
        if _level((a, c, f), .0075) and _level((b, d), .0075):
            if top and min(a, c, f) > max(b, d):
                out.append("RECTANGLE_TOP-")
            if not top and max(a, c, f) < min(b, d):
                out.append("RECTANGLE_BOTTOM+")
    if len(e) >= 3:
        p, v, s = e[-1]
        same = [x for x in e[:-1] if x[2] == s and p - x[0] >= 22]
        if same:
            q = max(same, key=lambda x: s * x[1])
            # nothing between the two may go beyond them, or it is not a double top or bottom
            if _level((q[1], v), .015) and all(s * x[1] <= max(s * q[1], s * v) for x in e if x[2] == s):
                out.append("DOUBLE_TOP-" if s > 0 else "DOUBLE_BOTTOM+")
    return out


def chart_patterns(close: pd.Series) -> pd.DataFrame:
    c = close.to_numpy(float)
    cols = [n + ("+" if m > 0 else "-") for n, (m, _) in CHARTS.items()][:10]
    hit = np.zeros((len(c), len(cols)), bool)
    if len(c) >= WINDOW:
        t = np.arange(WINDOW)
        k = np.exp(-0.5 * ((t[:, None] - t[None]) / SMOOTH) ** 2)
        k /= k.sum(1, keepdims=True)
        win = np.lib.stride_tricks.sliding_window_view(c, WINDOW)
        turn = np.sign(np.diff(win @ k.T, axis=1))
        flip = turn[:, :-1] * turn[:, 1:] < 0             # a smoothed turn at position j + 1
        idx = {n: i for i, n in enumerate(cols)}
        # The last turn must be exactly CONFIRM days old, so each pattern fires once, when it completes.
        for w in np.flatnonzero(flip[:, WINDOW - 2 - CONFIRM]):
            e = []
            for j in np.flatnonzero(flip[w]) + 1:
                if j > WINDOW - 1 - CONFIRM:
                    break
                s = 1 if turn[w, j - 1] > 0 else -1
                near = win[w, max(0, j - 1):j + 2]
                e.append((int(j), float(near.max() if s > 0 else near.min()), s))
            for n in _shapes(e):
                hit[w + WINDOW - 1, idx[n]] = True
    return pd.DataFrame(hit, index=close.index, columns=cols)


def detect(df: pd.DataFrame) -> pd.DataFrame:
    """One True/False column per entry of columns(), marked on the completing bar."""
    import talib
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    out = {}
    for n, (m, _) in CANDLES.items():
        r = getattr(talib, "CDL" + n)(o, h, l, c)
        if m is None:
            out[n + "+"], out[n + "-"] = r > 0, r < 0
        else:
            out[n + ("-" if m < 0 else "+" if m > 0 else "0")] = r != 0
    out = pd.DataFrame(out, index=df.index)
    peaks = candles.detect(df)[["three_mountains", "three_rivers"]]
    peaks.columns = ["THREE_MOUNTAINS-", "THREE_RIVERS+"]
    return pd.concat([out, chart_patterns(df["Close"]), peaks], axis=1)[columns()]


def recent(df: pd.DataFrame, bars: int = 3, chart_bars: int = 10) -> list[dict]:
    """Patterns completed lately: candlesticks in the last `bars` days, chart shapes in the last
    `chart_bars`. One-bar shapes that say nothing about direction are left out."""
    d = detect(df.tail(400)).tail(chart_bars)
    out = []
    for i, (day, row) in enumerate(d.iterrows()):
        for c in d.columns[row.to_numpy()]:
            chart = c[:-1] in CHARTS
            if textbook(c) and (chart or i >= len(d) - bars):
                out.append({"date": str(day.date()), "pattern": c[:-1].lower(), "type": "chart" if chart else "candle",
                            "textbook": "bullish" if textbook(c) > 0 else "bearish"})
    return out
