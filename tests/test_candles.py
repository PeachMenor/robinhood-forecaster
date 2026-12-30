"""Candlestick patterns on hand-drawn bars, and no look-ahead."""
import numpy as np
import pandas as pd
import pytest

from forecaster.knowledge import candles


def chart(last, direction=-1, n=30):
    """A steady trend of ordinary bars, then the given (open, high, low, close) bars, which are
    written relative to the last close."""
    rows, px = [], 100.0
    for _ in range(n):
        o, c = px, px + direction
        rows.append((o, max(o, c) + 0.3, min(o, c) - 0.3, c))
        px = c
    rows += [tuple(px + v for v in bar) for bar in last]
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.bdate_range("2024-01-01", periods=len(rows)))


CASES = {
    "hammer": ([(0, .55, -2, .5)], -1), "hanging_man": ([(0, .55, -2, .5)], 1),
    "inverted_hammer": ([(0, 2, -.05, .5)], -1), "shooting_star": ([(0, 2, -.05, .5)], 1),
    "bullish_engulfing": ([(-.2, 1.5, -.3, 1.4)], -1), "bearish_engulfing": ([(.2, .3, -1.5, -1.4)], 1),
    "morning_star": ([(0, .1, -2.1, -2), (-2.2, -2, -2.5, -2.1), (-2, -.4, -2.1, -.5)], -1),
    "evening_star": ([(0, 2.1, -.1, 2), (2.2, 2.5, 2, 2.1), (2, 2.1, .4, .5)], 1),
    "piercing_line": ([(0, .1, -2.1, -2), (-2.3, -.7, -2.4, -.8)], -1),
    "dark_cloud_cover": ([(0, 2.1, -.1, 2), (2.3, 2.4, .7, .8)], 1),
    "three_white_soldiers": ([(0, 1.1, -.1, 1), (.5, 2.1, .4, 2), (1.5, 3.1, 1.4, 3)], -1),
    "three_black_crows": ([(0, .1, -1.1, -1), (-.5, -.4, -2.1, -2), (-1.5, -1.4, -3.1, -3)], 1),
    "bullish_marubozu": ([(0, 2, 0, 2)], -1), "bearish_marubozu": ([(0, 0, -2, -2)], 1),
}


@pytest.mark.parametrize("name", CASES)
def test_pattern_is_found(name):
    last, trend = CASES[name]
    assert candles.detect(chart(last, trend))[name].iloc[-1]


def test_reversal_needs_the_trend():
    last, _ = CASES["hammer"]
    d = candles.detect(chart(last, 1)).iloc[-1]
    assert d["hanging_man"] and not d["hammer"]


def test_three_mountains():
    path = [90, 95, 100, 95, 90, 95, 100, 95, 90, 95, 100, 95, 91, 85]
    px = np.concatenate([np.linspace(a, b, 5)[:-1] for a, b in zip(path, path[1:])])
    df = pd.DataFrame({"Open": px, "High": px + .5, "Low": px - .5, "Close": px}, index=pd.bdate_range("2024-01-01", periods=len(px)))
    d = candles.detect(df)
    assert d["three_mountains"].sum() == 1 and not d["three_rivers"].any()


def test_no_look_ahead_and_score_range():
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, .01, 600)))
    o = np.r_[100, c[:-1]] * (1 + rng.normal(0, .003, 600))
    df = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * (1 + abs(rng.normal(0, .004, 600))),
                       "Low": np.minimum(o, c) * (1 - abs(rng.normal(0, .004, 600))), "Close": c},
                      index=pd.bdate_range("2020-01-01", periods=600))
    pd.testing.assert_frame_equal(candles.detect(df).iloc[:400], candles.detect(df.iloc[:400]))
    assert candles.score(df).abs().max() <= 1 and candles.detect(df).any().sum() > 10
    assert {r["pattern"] for r in candles.study({"X": df})} == set(candles.PATTERNS)
