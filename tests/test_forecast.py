from datetime import date, timedelta

import pandas as pd
import pytest

from forecaster.context.constraints import PortfolioState, TradeIdea, check
from forecaster.context.schema import load_profile
from forecaster.forecast import blend, engine, options, options_test, tracking
from forecaster.memory import feedback
from forecaster.memory.forecast_log import Forecast, ForecastLog, Reason

ROOT = engine.Path(__file__).resolve().parents[1]
D = date(2026, 1, 5)


@pytest.fixture
def profile():
    p = load_profile(ROOT / "context" / "templates")
    p.risk_score, p.options_allowed, p.options_use, p.max_option_premium_pct = 9, True, "short_term", 2.0
    p.margin_allowed, p.max_position_pct, p.max_sector_pct, p.min_confidence_to_show = False, 20.0, 50.0, .55
    p.emergency_cash_pct, p.cash_buffer_pct, p.excluded_sectors, p.excluded_tickers = 5, 10, [], []
    p.hedge_trigger_drawdown_pct, p.max_portfolio_drawdown_pct = 10, 20
    for h, a in (("short", 10), ("medium", 20), ("long", 70)):
        p.horizons[h].allocation_pct = a
    return p


def params(last=(0.75, 0.70), met=True):
    f = {"win_rate": last[0], "all_win_rate": last[1]}
    return {"horizons": {h: {"met": met, "folds": [f]} for h in ("medium", "long")}}


OPT = lambda ok: {"kinds": {"call": {"passed": ok}, "put": {"passed": False}}}


def make(symbol="AAA", horizon="long", vol=30.0, status="trade", ev=5.0, **kw):
    return {"symbol": symbol, "horizon": horizon, "instrument": "stock", "direction": "up", "status": status,
            "sector": "Tech" + symbol, "confidence": .78, "raw_confidence": .78, "trade_bar": .74, "volatility_pct": vol,
            "volatility_vs_norm": 1.0, "expected_value_pct": ev, "market_state": {"name": "uptrend_calm"}, "patterns": [],
            "note": "", "levels": {"entry": 100, "target": 125, "stop": 80, "reward_pct": 25, "risk_pct": 20,
                                   "target_basis": "resistance", "stop_basis": "20%"},
            "reasons": [{"category": "technical", "claim": "x", "expected_effect": "bullish", "weight": 1.0,
                         "source": "evidence:technicals"}], **kw}


def logged(log, horizon="long", exit_price=80.0, day=0, **kw):
    f = Forecast("AAA", horizon, D + timedelta(days=day), D + timedelta(days=day + 200), 100, "up", -20, 25, .7, .7,
                 [Reason("technical", "x", "bullish")], entry_price=100, target_price=125, stop_loss_price=80, **kw)
    log.add_forecast(f)
    if exit_price:
        log.resolve(f.id, D + timedelta(days=day + 5), exit_price, "hit_stop" if exit_price <= 80 else "expired")
    return f.id


# ---- options ----

def test_option_prices():
    c, p = options.price("call", 100, 100, 365, .2, .05), options.price("put", 100, 100, 365, .2, .05)
    assert c == pytest.approx(10.4506, abs=1e-3) and p == pytest.approx(5.5735, abs=1e-3)     # textbook values
    assert options.price("put", 90, 100, 0, .2) == 10
    assert options.implied_vol("call", c, 100, 100, 365) == pytest.approx(.2, abs=.02)


def test_option_plan_uses_the_ask_and_flags_bad_contracts():
    p = options.plan("put", 100, 90, 108, 100, D + timedelta(days=35), D, bid=4.0, ask=4.2)
    assert p["quoted"] and p["premium"] == 4.2 and p["return_at_target_pct"] > 50 > 0 > p["return_at_stop_pct"] >= -100
    assert p["return_if_flat_pct"] < 0 and not p["problems"]
    bad = options.plan("call", 100, 104, 92, 100, D + timedelta(days=7), D, bid=1.0, ask=2.0)
    assert len(bad["problems"]) >= 2
    assert options.pick_expiry([D + timedelta(days=x) for x in (7, 30, 60)], D) == D + timedelta(days=30)


def test_vector_and_single_prices_agree():
    import numpy as np
    v = options_test._price_v("put", np.array([.95]), 35, np.array([.5]))[0]
    assert v == pytest.approx(options.price("put", .95, 1, 35, .5), abs=1e-9)


# ---- limits ----

def test_option_rules(profile):
    def rules(**kw):
        return {v.rule for v in check(TradeIdea("A", "x", kw.pop("h", "short"), "up", .8, kw.pop("w", 1), uses_options=True,
                entry_price=100, target_price=130, stop_loss_price=90, **kw), profile) if v.severity == "block"}
    assert rules() == set()
    assert "options_use" in rules(h="long") and "option_premium" in rules(w=3) and "sells_options" in rules(sells_options=True)
    profile.options_use = "hedging"
    assert "options_use" in rules() and rules(is_hedge=True) == set()


def test_weak_results_cut_risk(profile, tmp_path):
    s = blend.sleeves(profile, params(), OPT(True), [])
    assert [s[h].factor for h in ("short", "medium", "long")] == [1, 1, 1] and s["long"].target_pct == 59.5
    assert blend.sleeves(profile, params(), OPT(False), [])["short"].paper
    assert blend.sleeves(profile, params(), None, [])["short"].paper
    assert blend.sleeves(profile, params((.6, .65)), OPT(True), [])["medium"].factor == .5
    assert blend.sleeves(profile, params(met=False), OPT(True), [])["long"].paper
    log = ForecastLog(tmp_path / "l.jsonl")
    for i in range(5):
        logged(log, day=i)
    assert blend.sleeves(profile, params(), OPT(True), list(log.state().values()))["long"].factor == .5
    for i in range(5):
        logged(log, day=i, size_pct=10)
    st = list(log.state().values())
    assert feedback.portfolio_drawdown(st) == pytest.approx(10)
    s = blend.sleeves(profile, params(), OPT(True), st)
    assert s["long"].factor == .125 and s["medium"].factor == .5        # the drawdown cuts every part


def test_mix_respects_every_limit(profile):
    calls = [make(f"S{i}", vol=v, ev=9 - i) for i, v in enumerate([30, 90, 90, 90, 90, 90, 90, 30, 30, 50, 50, 30])]
    sl = blend.sleeves(profile, params(), OPT(True), [])
    m = blend.allocate(calls, sl, profile, PortfolioState(cash_pct=100), D)
    assert m["used_pct"]["long"] <= 59.5 and m["by_tier_pct"].get("speculative", 0) <= 36
    assert all(c["size_pct"] <= 20 for c in calls) and calls[0]["size_pct"] > calls[1]["size_pct"] > 0
    assert any(c["status"] == "no_room" for c in calls)


def test_held_stock_and_margin_debt_stop_new_buys(profile):
    sl = blend.sleeves(profile, params(), OPT(True), [])
    a, b = make("AAA"), make("BBB")
    blend.allocate([a, b], sl, profile, PortfolioState({"AAA": 60}, {}, -120), D)
    assert (a["status"], a["size_pct"]) == ("no_room", 0) and b["status"] == "unfunded" and "margin" in b["blocks"][0]


# ---- log, report, tracking ----

def report(profile, calls, held=PortfolioState(cash_pct=100)):
    left = {(c["symbol"], c["horizon"]): c for c in calls}
    return engine.run(profile, params(), {"kinds": OPT(False)["kinds"]}, [], held, sorted({c["symbol"] for c in calls}),
                      ("medium", "long"), today=D, call=lambda s, h, *a: left.get((s, h)) or
                      {"symbol": s, "horizon": h, "instrument": "stock", "status": "pass", "confidence": .5})


def test_run_logs_once_and_ends_with_the_disclaimer(profile, tmp_path):
    r = report(profile, [make("AAA"), make("BBB", status="watch")])
    log = ForecastLog(tmp_path / "l.jsonl")
    assert len(engine.record(r, log)) == 1 and engine.record(r, log) == []
    s = log.open_forecasts()[0].forecast
    assert (s.mode, s.instrument, s.ticker) == ("trade", "stock", "AAA") and s.size_pct > 0
    text = engine.save(r, tmp_path).read_text()
    assert text.strip().endswith(engine.FOOTER) and "| AAA | long |" in text


def test_unfunded_calls_are_logged_on_paper(profile, tmp_path):
    r = report(profile, [make("AAA")], PortfolioState(cash_pct=-50))
    log = ForecastLog(tmp_path / "l.jsonl")
    engine.record(r, log)
    assert log.open_forecasts()[0].forecast.mode == "paper" and r["from_cash"]["calls"]


def frame(rows):
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"],
                        index=pd.bdate_range(D + timedelta(days=1), periods=len(rows)))


def test_check_takes_the_first_level_touched(tmp_path):
    log = ForecastLog(tmp_path / "l.jsonl")
    fid = logged(log, exit_price=None)
    bars = frame([(100, 126, 99, 120), (120, 121, 70, 75)])          # target first, stop the day after
    out = tracking.check(log, D + timedelta(days=60), bars=lambda s, d: bars[bars.index >= pd.Timestamp(d)])
    assert out[0]["result"] == "hit_target" and log.state()[fid].trade_return_pct == 25


def test_check_records_reasons_and_expires(tmp_path):
    log = ForecastLog(tmp_path / "l.jsonl")
    f = Forecast("AAA", "short", D, D + timedelta(days=14), 100, "up", -20, 25, .7, .7,
                 [Reason("macro", "sector up", "bullish", source="evidence:sector")], entry_price=100, target_price=125,
                 stop_loss_price=80)
    log.add_forecast(f)
    bars = lambda s, d: frame([(100, 105, 99, 104)] * 9)
    assert tracking.check(log, D + timedelta(days=3), bars, lambda *a: -.5)[0]["result"] == "open"
    assert log.state()[f.id].latest_verdicts()[f.reasons[0].id].verdict == "contradicted"
    assert tracking.check(log, D + timedelta(days=14), bars, lambda *a: .5)[0]["result"] == "expired"
    assert not log.open_forecasts()


def test_option_results_are_measured_on_the_premium(tmp_path):
    log = ForecastLog(tmp_path / "l.jsonl")
    o = options.plan("put", 100, 90, 110, 100, D + timedelta(days=35), D, iv=.4)
    f = Forecast("AAA", "short", D, D + timedelta(days=14), 100, "down", -10, 10, .5, .5,
                 [Reason("technical", "x", "bearish")], entry_price=100, target_price=90, stop_loss_price=110,
                 mode="paper", instrument="put", option=o)
    log.add_forecast(f)
    s = log.resolve(f.id, D + timedelta(days=5), 90, "hit_target")
    assert s.trade_return_pct > 60
    assert feedback.trade_stats([s]) is None and feedback.trade_stats([s], "paper").trades == 1
    with pytest.raises(ValueError, match="call or put needs"):
        log.add_forecast(Forecast("A", "short", D, D + timedelta(days=9), 100, "down", -1, 1, .5, .5,
                                  [Reason("technical", "x", "bearish")], entry_price=100, target_price=90,
                                  stop_loss_price=110, instrument="put"))


def test_long_call_stop_is_seen_the_next_day(tmp_path):
    log = ForecastLog(tmp_path / "l.jsonl")          # long calls get a reason check only every 30 days
    logged(log, exit_price=None)
    calm, crash = frame([(100, 101, 99, 100)]), frame([(100, 101, 99, 100), (90, 91, 70, 75)])
    assert tracking.check(log, D, lambda s, d: calm) == []
    assert tracking.check(log, D + timedelta(days=1), lambda s, d: calm)[0]["result"] == "open"
    assert not log.open_forecasts()[0].checkpoints
    assert tracking.check(log, D + timedelta(days=4), lambda s, d: crash)[0]["result"] == "hit_stop"
