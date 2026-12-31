import json

import numpy as np
import pandas as pd
import pytest

from forecaster.knowledge import pattern_study as ps
from forecaster.knowledge import patterns


def walk(seed, n=700, start="2020-06-01"):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, .015, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, .004, n))
    h, l = np.maximum(o, c) * (1 + r.random(n) * .01), np.minimum(o, c) * (1 - r.random(n) * .01)
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, pd.bdate_range(start, periods=n))


@pytest.fixture(scope="module")
def frames():
    return {f"S{i}": walk(i) for i in range(12)}


def test_library_is_complete_and_never_looks_ahead(frames):
    import talib
    assert {"CDL" + n for n in patterns.CANDLES} == set(talib.get_function_groups()["Pattern Recognition"])
    df = frames["S0"]
    whole, cut = patterns.detect(df), patterns.detect(df.iloc[:400])
    assert list(whole) == patterns.columns()
    pd.testing.assert_frame_equal(whole.iloc[:400], cut, check_freq=False)


def test_chart_shapes_are_found():
    def series(points):
        x = np.interp(np.arange(points[-1][0] + 1), *zip(*points))
        return pd.Series(x, pd.bdate_range("2021-01-01", periods=len(x)))
    hs = series([(0, 90), (12, 100), (18, 95), (25, 108), (32, 95), (39, 100), (55, 85)])
    assert patterns.chart_patterns(hs)["HEAD_SHOULDERS-"].any()
    assert patterns.chart_patterns(200 - hs)["INV_HEAD_SHOULDERS+"].any()
    dt = series([(0, 80), (10, 90), (22, 100), (35, 90), (47, 100), (65, 80)])
    assert patterns.chart_patterns(dt)["DOUBLE_TOP-"].any()
    assert not patterns.chart_patterns(series([(0, 50), (80, 100)])).any().any()


def test_outcomes_enter_next_open_and_stop_out(frames):
    df = walk(1, 120).copy()
    df[["Open", "High", "Low", "Close"]] = 100.0
    df["High"], df["Low"] = 101.0, 99.0                       # ATR 2, stop 6% below entry
    df.iloc[82, df.columns.get_loc("Low")] = 90.0
    o = ps.outcomes({"A": df}, str(df.index[60].date()), str(df.index[-1].date()))
    assert o["net"][5]["A"].iloc[80] == pytest.approx(-6 - .10, abs=.01)
    assert o["net"][5]["A"].iloc[70] == pytest.approx(-.10)
    assert o["net"][5]["A"].iloc[-5:].isna().all()            # needs prices past the end
    assert o["net"][5]["A"].iloc[:60].isna().all()


def test_a_planted_edge_is_found_and_noise_does_not_pass(frames, monkeypatch):
    def planted(df):
        d = pd.DataFrame(False, df.index, patterns.columns())
        up = df["Close"].shift(-6) / df["Open"].shift(-1) - 1
        d["HAMMER+"] = up > up.quantile(.8)                   # peeks on purpose: a true edge
        d["DOJI0"] = np.random.default_rng(len(df)).random(len(df)) < .2
        return d
    monkeypatch.setattr(patterns, "detect", planted)
    m = ps.learn(frames, "2021-01-01", "2021-12-31")
    got = {x["pattern"]: x for x in m}
    assert got["HAMMER+"]["use"] == "buy" and got["HAMMER+"]["edge_pct"] > 1
    r = ps.trade(frames, [got["HAMMER+"]], "2022-01-01", "2022-12-31")["summary"]
    assert r["checks"]["beats_peers"] and r["edge_pct"] > 1
    n = ps.trade(frames, [{**got["HAMMER+"], "pattern": "DOJI0"}], "2022-01-01", "2022-12-31")["summary"]
    assert not n["passed"]


def test_the_map_cannot_see_the_next_year(frames):
    cut = {s: df[df.index < "2022-01-01"] for s, df in frames.items()}
    assert ps.learn(cut, "2021-01-01", "2021-12-31") == ps.learn(frames, "2021-01-01", "2021-12-31")


def test_pick_is_balanced_repeatable_and_disjoint():
    pool = [{"symbol": f"{k}{i}", "sector": k} for k, n in {"a": 200, "b": 100, "c": 50}.items() for i in range(n)]
    a, b = ps.pick(pool)
    assert (len(a), len(b)) == (100, 50) and not set(a) & set(b) and (a, b) == ps.pick(pool)
    for g, n in ((a, 100), (b, 50)):
        assert abs(sum(s[0] == "a" for s in g) / n - 200 / 350) < .1


def test_a_changed_lock_and_a_second_look_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "DIR", tmp_path)
    monkeypatch.setattr(ps, "LOCK", tmp_path / "map.json")
    with pytest.raises(ValueError, match="No locked map"):
        ps.run("map")
    body = {"rules": ps.RULES, "map": [], "map_stocks": [], "new_stocks": []}
    ps.LOCK.write_text(json.dumps({"sha256": ps._sha(body), **body}))
    (tmp_path / "result_new.json").write_text("{}")
    with pytest.raises(ValueError, match="already used"):
        ps.run("new")
    ps.LOCK.write_text(json.dumps({"sha256": ps._sha(body), **body, "map": [1]}))
    with pytest.raises(ValueError, match="changed"):
        ps.load()
