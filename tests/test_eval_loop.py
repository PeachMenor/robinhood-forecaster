"""Offline tests for the eval loop (backtest), technicals and the per-ticker evidence loop."""
import numpy as np
import pandas as pd
import pytest

from forecaster.knowledge import backtest as bt, evidence as ev, technicals as tech
from forecaster.knowledge.news import NewsStore


def bars(n=400, seed=1, drift=0.0005):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.02, n)))
    idx = pd.bdate_range("2022-01-03", periods=n)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": 1e6}, index=idx)


# ---- technicals -----------------------------------------------------------------

def test_signals_never_look_ahead():
    df = bars()
    full = tech.signal_frame(df, df, df["Close"] * 0 + 18)
    cut = 300
    changed = df.copy()
    changed.iloc[cut:, :4] *= 3                     # rewrite the future
    again = tech.signal_frame(changed, changed, changed["Close"] * 0 + 18)
    cols = tech.SIGNALS + ["near_resistance", "near_support"]
    pd.testing.assert_frame_equal(full.iloc[:cut][cols], again.iloc[:cut][cols])
    assert full[tech.SIGNALS].iloc[250:].abs().max().max() <= 1.0


def test_trade_levels():
    lv = tech.trade_levels(100, 2, "up", "short", 20, resistances=[101, 104, 140], supports=[97])
    assert lv["target"] == 104 and lv["target_basis"] == "resistance"    # 101 is under one ATR away
    assert lv["stop"] == 80 and lv["stop_basis"] == "20% from entry"     # fixed by default
    lv = tech.trade_levels(100, 2, "up", "short", 20, [140], [97], stop_mode="support")
    assert lv["stop"] == 96 and lv["target"] == pytest.approx(100 + 2 * 10 ** 0.5, abs=0.01)
    lv = tech.trade_levels(100, 2, "up", "short", 20, [], [50], stop_mode="support")
    assert lv["stop"] == 80                                              # never wider than 20%


def test_volatility_stop_is_tighter_for_calm_stocks():
    lv = tech.trade_levels(100, 1, "up", "short", 20, [], [], stop_mode="atr")
    assert lv["stop"] == pytest.approx(100 - 2 * 10 ** 0.5, abs=0.01) and "volatility" in lv["stop_basis"]
    assert tech.trade_levels(100, 5, "up", "short", 20, [], [], stop_mode="atr")["stop"] == 80   # capped at 20%


def test_market_states():
    idx = pd.bdate_range("2022-01-03", periods=300)
    up = pd.DataFrame({"Close": np.linspace(100, 200, 300)}, index=idx)
    down = pd.DataFrame({"Close": np.linspace(200, 100, 300)}, index=idx)
    vix = pd.Series(np.where(np.arange(300) < 250, 15.0, 30.0), index=idx)
    assert list(tech.market_states(idx[[240, 299]], up, vix)) == ["uptrend_calm", "uptrend_volatile"]
    assert tech.market_states(idx[-1:], down, vix)[0] == "downtrend_volatile"
    sig = tech.signal_frame(bars(), bars(seed=2), vix.reindex(bars().index).ffill())
    assert {"vol_regime", "vix_trend"} <= set(sig.columns)


def test_simulate():
    hi = np.array([100, 101, 103, 110.0])
    lo = np.array([100, 99, 95, 100.0])
    cl = np.array([100, 100, 100, 105.0])
    assert tech.simulate(hi, lo, cl, 0, 3, "up", 102, 90) == ("hit_target", pytest.approx(2.0))
    assert tech.simulate(hi, lo, cl, 0, 3, "up", 102, 96)[0] == "hit_stop"   # bar 2 touches both: stop
    assert tech.simulate(hi, lo, cl, 0, 3, "up", 120, 80) == ("expired", pytest.approx(5.0))
    assert tech.simulate(hi, lo, cl, 1, 3, "up", 120, 80) is None


# ---- calibration and the pass/fail test -------------------------------------------

def test_calibration_is_monotonic_and_shrunk():
    rng = np.random.default_rng(0)
    raw = rng.uniform(-1, 1, 5000)
    win = rng.uniform(0, 1, 5000) < 0.4 + 0.3 * (raw > 0.5)
    cal = bt.fit_calibration(raw, win)
    assert all(a <= b for a, b in zip(cal.win_rate, cal.win_rate[1:]))
    assert cal.apply(0.9) > 0.6 and cal.apply(-0.9) < 0.5
    assert bt.Calibration.from_dict(cal.to_dict()).apply(0.9) == cal.apply(0.9)


def test_high_conf_check_demands_skill():
    rng = np.random.default_rng(1)
    ret = np.where(rng.uniform(size=1000) < 0.75, 2.0, -5.0)
    # every trade rated 75%: the 70% comes from the setup, not from picking
    chk = bt.high_conf_check(np.full(1000, 0.75), ret)
    assert not chk["met"] and "no better than taking every trade" in chk["reason"]
    # the model rates the winners higher: real skill
    conf = np.where(ret > 0, 0.8, 0.5)
    conf[:50] = 0.8
    assert bt.high_conf_check(conf, ret)["met"]
    assert not bt.high_conf_check(np.full(1000, 0.5), ret)["met"]


def test_evaluate_finds_a_predictive_signal():
    rng = np.random.default_rng(2)
    n = 6000
    X = rng.uniform(-1, 1, (n, len(tech.SIGNALS)))
    p_win = 0.45 + 0.4 * (X[:, 0] > 0.6)                   # only "trend" carries information
    ret = np.where(rng.uniform(size=n) < p_win, 3.0, -3.0)
    days = np.sort(rng.integers(730000, 732000, n))
    r = bt.evaluate_horizon(bt.Samples(X, ret, days), "short", trials=40)
    assert r["met"], r["test_high_confidence"]
    assert r["weights"]["trend"] == max(r["weights"].values())


def test_evaluate_rejects_noise():
    rng = np.random.default_rng(3)
    n = 6000
    X = rng.uniform(-1, 1, (n, len(tech.SIGNALS)))
    ret = np.where(rng.uniform(size=n) < 0.55, 3.0, -3.0)
    r = bt.evaluate_horizon(bt.Samples(X, ret, np.sort(rng.integers(730000, 732000, n))), "short", trials=40)
    assert not r["met"]


def state_samples(seed=4, n=8000, bad_state="downtrend_volatile", drift=False):
    """The signal works in every market state but one; with drift, it stops working lately."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, len(tech.SIGNALS)))
    st = rng.choice(tech.STATES, n, p=[0.4, 0.2, 0.1, 0.3])
    days = np.sort(rng.integers(730000, 734000, n))
    good = X[:, 0] > 0.6
    edge = np.where(st == bad_state, -0.25, 0.4) * good
    if drift:
        edge = np.where(days > np.quantile(days, 0.88), -0.3 * good, edge)
    ret = np.where(rng.uniform(size=n) < 0.45 + edge, 3.0, -3.0)
    return bt.Samples(X, ret, days, [], {}, st)


def test_walk_forward_blocks_the_state_where_the_model_fails():
    r = bt.evaluate_horizon(state_samples(), "short", trials=30)
    assert len(r["folds"]) == bt.FOLDS and r["met"]
    # the calibration for that state learns it and rarely reaches the bar there; either way no trades
    assert r["states"]["downtrend_volatile"]["status"] in {"blocked", "untested"}
    assert r["states"]["uptrend_calm"]["status"] == "ok"
    # the volatile downtrend gets its own, lower curve: the same score means less there
    hi = 0.9
    cal = lambda n: bt.Calibration.from_dict(r["states"][n]["calibration"]).apply(hi)
    assert cal("downtrend_volatile") < cal("uptrend_calm")


def test_walk_forward_catches_drift():
    r = bt.evaluate_horizon(state_samples(drift=True), "short", trials=30)
    assert r["drift"] and not r["met"] and "latest period" in r["test_high_confidence"]["reason"]
    assert not bt.evaluate_horizon(state_samples(), "short", trials=30)["drift"]


def test_run_widens_evidence_until_met(monkeypatch):
    calls = []

    def fake_build(symbols, period, horizon, stop_pct, loader, scale, mode):
        calls.append(period)
        rng = np.random.default_rng(len(symbols) + (period == "max"))
        n = 6000
        X = rng.uniform(-1, 1, (n, len(tech.SIGNALS)))
        edge = 0.4 if period == "max" else 0.0            # only the last stage has signal
        ret = np.where(rng.uniform(size=n) < 0.45 + edge * (X[:, 0] > 0.6), 3.0, -3.0)
        return bt.Samples(X, ret, np.sort(rng.integers(730000, 732000, n)), list(symbols))
    monkeypatch.setattr(bt, "build_samples", fake_build)
    out = bt.run(horizons=("short",), trials=20, log=lambda *a: None)
    assert out["horizons"]["short"]["met"] and out["horizons"]["short"]["stage"].startswith("+ full history")
    assert calls.count("10y") == 2 * len(bt.TARGET_SCALES) * len(bt.STOP_MODES)


# ---- evidence loop ------------------------------------------------------------

PARAMS = {"stop_pct": 20, "horizons": {h: {
    "weights": bt.DEFAULT_WEIGHTS, "calibration": {}, "trade_threshold": 0.70, "met": h != "medium",
    "test_high_confidence": {}, "target_scale": 1.0, "stop_mode": "fixed"} for h in ("short", "medium", "long")}}


def fake_collectors(monkeypatch, p0=0.66, score=0.5, web="ok", fail=None, earnings_inside=False,
                    levels=None, state=None):
    def make(name):
        def f(ctx):
            if name == fail:
                raise RuntimeError("source down")
            if name == "technicals":
                return ev.Evidence(name, "ok", None, {"calibrated_probability": p0, "market_state": state,
                                                      "levels": levels or {"entry": 100, "target": 110, "stop": 80,
                                                                           "reward_pct": 10, "risk_pct": 20}})
            if name == "news_web" and web != "ok":
                return ev.Evidence(name, "needs_agent", None, {"queries": ["q"]})
            if name == "earnings":
                return ev.Evidence(name, "ok", 0.0, {"inside_horizon": earnings_inside})
            return ev.Evidence(name, "ok", score, {})
        return f
    for n in ev.COLLECTORS:
        monkeypatch.setitem(ev.COLLECTORS, n, make(n))
    monkeypatch.setattr(ev.data, "_info", lambda t: {"shortName": "Test"})
    monkeypatch.setattr(ev.data, "ticker", lambda s: None)


def run(tmp_path, horizon="short"):
    return ev.run("TEST", horizon, params=PARAMS, news=NewsStore(tmp_path / "n.jsonl"), save=False)


def test_loop_trades_when_evidence_agrees(monkeypatch, tmp_path):
    fake_collectors(monkeypatch, p0=0.66, score=0.6)
    out = run(tmp_path)
    assert out["status"] == "trade" and out["confidence"] >= 0.70 and out["levels"]["stop"] == 80
    assert len(out["rounds"]) == 1


def test_loop_watch_on_unvalidated_horizon(monkeypatch, tmp_path):
    fake_collectors(monkeypatch, p0=0.66, score=0.6)
    assert run(tmp_path, "medium")["status"] == "watch"


def test_loop_asks_agent_for_web_news(monkeypatch, tmp_path):
    fake_collectors(monkeypatch, p0=0.66, score=0.5, web="needs")
    out = run(tmp_path)
    assert out["status"] == "needs_agent" and out["needs_agent"]["news_web"]["queries"]


def test_loop_skips_search_when_hopeless(monkeypatch, tmp_path):
    fake_collectors(monkeypatch, p0=0.40, score=-0.5, web="needs")
    out = run(tmp_path)
    assert out["status"] == "pass" and out["needs_agent"] is None


def test_loop_deepens_in_grey_zone(monkeypatch, tmp_path):
    fake_collectors(monkeypatch, p0=0.60, score=0.25)
    out = run(tmp_path)
    assert out["rounds"][0]["decision"] == "deepen"
    assert any("weekly_trend" in f for f in out["rounds"][1]["fetched"])
    assert out["status"] in {"trade", "pass"} and len(out["rounds"]) == 2


def test_loop_reports_failed_sources(monkeypatch, tmp_path):
    fake_collectors(monkeypatch, p0=0.66, score=0.6, fail="analysts")
    out = run(tmp_path)
    assert out["status"] == "insufficient_data" and "analysts" in out["failed"]
    assert len(out["rounds"]) == ev.MAX_ROUNDS                  # retried before giving up


def test_earnings_shrink_short_only(monkeypatch, tmp_path):
    fake_collectors(monkeypatch, p0=0.66, score=0.6, earnings_inside=True)
    short, long_ = run(tmp_path, "short"), run(tmp_path, "long")
    assert "earnings inside horizon" in short["confidence_parts"]
    assert "earnings inside horizon" not in long_["confidence_parts"]
    assert short["confidence"] < long_["confidence"] or short["status"] != "trade"


def test_web_search_marker(tmp_path):
    st = NewsStore(tmp_path / "n.jsonl")
    assert st.last_searched("NVDA") is None
    st.mark_searched(["nvda"])
    assert st.last_searched("NVDA") is not None


def test_loop_passes_on_negative_expected_value(monkeypatch, tmp_path):
    # 72% to win 3% against a 20% stop: 0.72 x 3 - 0.28 x 20 < 0
    fake_collectors(monkeypatch, p0=0.66, score=0.6,
                    levels={"entry": 100, "target": 103, "stop": 80, "reward_pct": 3, "risk_pct": 20})
    out = run(tmp_path)
    assert out["confidence"] >= 0.70 and out["status"] == "pass" and out["expected_value_pct"] < 0


def test_loop_uses_market_state(monkeypatch, tmp_path):
    blocked = {"name": "downtrend_volatile", "trade_bar": 0.70, "status": "blocked"}
    fake_collectors(monkeypatch, p0=0.66, score=0.6, state=blocked)
    out = run(tmp_path)
    assert out["status"] == "watch" and "lost money" in out["note"]
    strict = {"name": "uptrend_calm", "trade_bar": 0.80, "status": "ok"}
    fake_collectors(monkeypatch, p0=0.66, score=0.6, state=strict)
    out = run(tmp_path)
    assert out["trade_bar"] == 0.80 and out["status"] != "trade"


def test_bunched_trades_do_not_pass():
    """Thousands of trades taken in a handful of weeks are a few bets, not proof."""
    s = state_samples()
    s.days = np.sort(np.random.default_rng(5).choice(np.arange(730000, 734000, 7)[:24], len(s)))
    r = bt.evaluate_horizon(s, "short", trials=30)
    assert not r["met"] and "different weeks" in r["test_high_confidence"]["reason"]


def test_a_lucky_pass_is_rejected(monkeypatch):
    """A horizon that passes from one random start but not from the others has not passed."""
    monkeypatch.setattr(bt, "stages", lambda stop: [{"name": "one", "symbols": ["X"], "period": "10y"}])
    monkeypatch.setattr(bt, "TARGET_SCALES", [1.0])
    monkeypatch.setattr(bt, "STOP_MODES", ["fixed"])
    monkeypatch.setattr(bt, "build_samples", lambda *a: state_samples())
    real = bt.evaluate_horizon

    def lucky(s, h, trials=150, seed=7, target=0.7):
        r = real(s, h, 20, seed, target)
        r["met"] = r["test_high_confidence"]["met"] = seed == 7
        return r
    monkeypatch.setattr(bt, "evaluate_horizon", lucky)
    r = bt.run(horizons=("short",), trials=20, log=lambda *a: None)["horizons"]["short"]
    assert not r["met"] and r["restarts"]["passed"] == 1 and "luck" in r["test_high_confidence"]["reason"]
