"""The training loop, on made-up prices: no network, nothing written outside tmp_path."""
import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from forecaster.context.constraints import PortfolioState
from forecaster.forecast import final
from forecaster.knowledge import evidence
from forecaster.knowledge.news import NewsStore
from forecaster.training import LENGTHS, daily, days, headstart, learn, model as mdl, picker, scoreboard

NAMES = [f"S{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(60)]


def bars(seed, n=700, end="2027-01-29", vol=0.02):
    rng = np.random.default_rng(seed)
    idx = [d for d in pd.bdate_range(end=end, periods=n) if d.date() not in days.CLOSED]
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, vol, len(idx))))
    o = c * np.exp(rng.normal(0, vol / 3, len(idx)))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.005, "Low": np.minimum(o, c) * .995, "Close": c, "Volume": 1e6},
                        index=pd.DatetimeIndex(idx))


@pytest.fixture(scope="module")
def market():
    out = {s: bars(i) for i, s in enumerate(NAMES + ["SPY", *sorted(set(evidence.SECTOR_ETF.values()))])}
    out["^VIX"] = bars(999, vol=0.03).assign(Close=18.0)
    return out


def blank_model():
    price = {"mean": [0.0] * len(mdl.FEATURES), "std": [1.0] * len(mdl.FEATURES), "coef": [0.05] + [0.02] * len(mdl.FEATURES)}
    return {"version": 1, "adopted": "2027-01-01", "features": mdl.FEATURES,
            "lengths": {k: {"price": price, "recipe": headstart.RECIPES[0], "evidence": mdl.start_evidence()} for k in LENGTHS}}


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=days.NY)


def morning(tmp_path, monkeypatch, market, when="2027-01-04T09:05", **kw):
    monkeypatch.setattr(mdl, "load", lambda *a: blank_model())
    picks = [{"symbol": s, "group": "news", "gics": "Energy", "read": [],
              "headlines": [{"title": "Shares surge after record profit beat", "date": "2027-01-04T08:00:00+00:00"}]} for s in NAMES]
    seen = {}

    def fetch(symbols, start):
        seen["symbols"] = symbols
        return {s: market[s] for s in symbols if s in market}
    out = daily.morning(tmp_path, at(when), pick=lambda *a: picks, fetch=fetch, news=NewsStore(tmp_path / "news.jsonl"),
                        more=lambda names: {s: ({"analysts": 0.5}, {"sector": "Technology"}) for s in names}, log=lambda *_: None, **kw)
    return out


# ---- calendar ---------------------------------------------------------------

def test_trading_calendar():
    assert not days.is_trading_day(date(2027, 1, 1)) and days.is_trading_day(date(2026, 12, 31))
    assert days.next_trading_day(date(2026, 12, 31)) == date(2027, 1, 4)
    assert days.ends_week(date(2026, 12, 31)) and not days.ends_week(date(2027, 1, 7))
    assert days.closed_through(at("2027-01-04T16:10")) == date(2027, 1, 3)
    assert days.closed_through(at("2027-01-04T16:30")) == date(2027, 1, 4)
    with pytest.raises(ValueError):
        days.is_trading_day(date(2029, 1, 2))


# ---- the model and the head start ------------------------------------------------

def test_features_use_nothing_from_later_bars(market):
    df, spy, vix = market["SAA"], market["SPY"], market["^VIX"]["Close"]
    full = mdl.features(df, spy, vix).iloc[400]
    cut = mdl.features(df.iloc[:401], spy.iloc[:401], vix.iloc[:401]).iloc[-1]
    pd.testing.assert_series_equal(full, cut, check_names=False)


def test_rows_know_only_the_day_before_and_score_from_the_open(market):
    df = market["SAA"]
    rows = headstart.stock_rows(df, market["SPY"], market["^VIX"]["Close"])
    d = rows.index[50]
    i = df.index.get_loc(d)
    before = mdl.features(df, market["SPY"], market["^VIX"]["Close"]).iloc[i - 1]
    assert np.allclose(rows.loc[d, mdl.FEATURES].astype(float), before[mdl.FEATURES].astype(float), atol=1e-5)
    assert rows.loc[d, "r_1d"] == pytest.approx((df["Close"].iloc[i] / df["Open"].iloc[i] - 1) * 100, rel=1e-4)
    assert rows.loc[d, "r_1w"] == pytest.approx((df["Close"].iloc[i + 4] / df["Open"].iloc[i] - 1) * 100, rel=1e-4)


def synthetic_rows(strength, seed=0):
    rng = np.random.default_rng(seed)
    d = np.repeat(pd.bdate_range("2019-01-01", "2023-12-31"), 40)
    X = rng.normal(size=(len(d), len(mdl.FEATURES)))
    df = pd.DataFrame(X, columns=mdl.FEATURES)
    df["date"], df["symbol"] = d, np.tile([f"T{i}" for i in range(40)], len(d) // 40)
    df["r_1d"] = strength * X[:, 0] + rng.normal(size=len(d))
    return df


def test_replay_finds_a_planted_signal_and_nothing_in_noise():
    recipe = {"years": 20, "ridge": 0.001}
    real = headstart.summary(headstart.walk(synthetic_rows(0.5), "1d", recipe, [2022, 2023]), "1d")
    noise = headstart.summary(headstart.walk(synthetic_rows(0.0), "1d", recipe, [2022, 2023]), "1d")
    assert real["top_right"] > 0.75 and real["edge_t"] > 10
    assert abs(noise["top_right"] - 0.5) < 0.03 and abs(noise["edge_t"]) < 3


def test_training_leaves_out_results_not_yet_known():
    rows = synthetic_rows(0.0)
    rows["r_1m"] = np.where(rows["date"] >= "2021-12-20", 5.0, np.random.default_rng(1).normal(size=len(rows)))
    until = pd.Timestamp("2022-01-01")
    a = headstart.train(rows, "1m", {"years": 20, "ridge": .03}, until)
    b = headstart.train(rows[rows["date"] < "2021-12-02"], "1m", {"years": 20, "ridge": .03}, until)
    assert np.allclose(a["coef"], b["coef"])


def test_confidence_is_scaled_to_what_it_was_worth():
    rng = np.random.default_rng(0)
    z = rng.normal(0.4, 1, 20000)
    y = (rng.random(20000) < mdl.sigmoid(0.2 + 0.3 * z)).astype(float)
    shift, slope = mdl.honest(z, y)
    assert slope == pytest.approx(0.3, abs=0.05) and shift == pytest.approx(0.2, abs=0.05)
    assert mdl.honest(z, 1 - y)[1] == 0.1                                       # the order of the stocks is kept
    m = blank_model()["lengths"]["1d"]["price"]
    wild = np.full((1, len(mdl.FEATURES)), 50.0)
    assert mdl.price_logit(m, wild) == mdl.price_logit(m, np.full_like(wild, 3.0))


def test_evidence_nudge_is_capped():
    ev = {"slope": 1.0, "shift": 0.0, "weights": {k: 0.3 for k in mdl.EVIDENCE}}
    p = mdl.combine(np.zeros(1), np.ones((1, len(mdl.EVIDENCE))), ev)[0]
    assert p == pytest.approx(1 / (1 + np.exp(-evidence.TOTAL_NUDGE_CAP)))


# ---- picking --------------------------------------------------------------------

def test_picker_takes_half_from_the_news_and_rotates_the_rest(tmp_path):
    now = datetime.fromisoformat("2027-01-04T13:00:00+00:00")
    members = [{"symbol": f"M{chr(65 + i // 26)}{chr(65 + i % 26)}", "sector": "Energy", "added": "2000"} for i in range(200)]
    hot = [f"H{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(60)]
    head = lambda syms: {s: [{"title": "x", "date": "2027-01-04T10:00:00+00:00"}] * (s in hot) for s in syms}
    news = NewsStore(tmp_path / "n.jsonl")
    a = picker.pick(now.date(), 0, news, ("HAA",), now, members, lambda: hot, head)
    b = picker.pick(now.date(), 1, news, ("HAA",), now, members, lambda: hot, head)
    assert len(a) == len(b) == 110 and "HAA" not in {p["symbol"] for p in a}
    rot = [{p["symbol"] for p in x[:100] if p["group"] == "rotating"} for x in (a, b)]
    assert len(rot[0]) == 50 and not rot[0] & rot[1]
    assert len({p["symbol"] for p in a}) == 110


# ---- morning and evening ----------------------------------------------------------

def test_morning_locks_before_the_open_and_only_once(tmp_path, monkeypatch, market):
    day = morning(tmp_path, monkeypatch, market)
    assert len(day["rows"]) == 60 and day["prices_through"] == "2026-12-31"
    f = day["rows"][0]["f"]
    assert set(f) == set(LENGTHS) and all(0.5 <= v["confidence"] < 1 for v in f.values())
    assert sum(r["f"]["1d"]["top"] for r in day["rows"]) == 10
    assert day["rows"][0]["evidence"]["news_yahoo"] > 0 and day["rows"][0]["evidence"]["insiders"] is None
    assert morning(tmp_path, monkeypatch, market) is None                                 # already locked
    assert morning(tmp_path, monkeypatch, market, "2027-01-05T09:30") is None             # late
    assert morning(tmp_path, monkeypatch, market, "2027-01-02T08:00") is None             # Saturday
    assert len(daily.locked_days(tmp_path)) == 1


def test_morning_that_runs_past_the_open_does_not_count(tmp_path, monkeypatch, market):
    ticks = iter([at("2027-01-04T09:20")] * 2 + [at("2027-01-04T09:31")] * 5)
    monkeypatch.setattr(days, "now_ny", lambda: next(ticks))
    monkeypatch.setattr(mdl, "load", lambda *a: blank_model())
    picks = [{"symbol": s, "group": "news", "gics": None, "read": [], "headlines": []} for s in NAMES]
    out = daily.morning(tmp_path, pick=lambda *a: picks, fetch=lambda s, start: {x: market[x] for x in s}, more=lambda n: {},
                        news=NewsStore(tmp_path / "n"), log=lambda *_: None)
    assert out is None and not daily.locked_days(tmp_path)


def test_practice_run_is_kept_apart(tmp_path, monkeypatch, market):
    assert morning(tmp_path, monkeypatch, market, "2027-01-02T12:00", practice=True)["practice"]
    assert not daily.locked_days(tmp_path) and daily.results(tmp_path).empty


def test_changed_forecast_is_caught(tmp_path, monkeypatch, market):
    morning(tmp_path, monkeypatch, market)
    f = tmp_path / "days" / "2027-01-04.json"
    d = json.loads(f.read_text())
    d["rows"][0]["f"]["1d"]["up"] = 0.99
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="changed after"):
        daily.evening(tmp_path, at("2027-01-04T17:00"), log=lambda *_: None)


def test_evening_scores_what_is_due_once(tmp_path, monkeypatch, market):
    morning(tmp_path, monkeypatch, market)
    get = lambda s, start: {x: market[x] for x in s}
    quiet = lambda *_: None
    assert daily.evening(tmp_path, at("2027-01-04T15:00"), get, quiet) == []
    first = daily.evening(tmp_path, at("2027-01-04T16:30"), get, quiet)
    assert [r["length"] for r in first] == ["1d"]
    df = market["SAA"].loc["2027-01-04"]
    assert first[0]["returns"]["SAA"] == pytest.approx((df["Close"] / df["Open"] - 1) * 100, abs=1e-3)
    later = daily.evening(tmp_path, at("2027-01-08T16:30"), get, quiet)              # two missed evenings caught up
    assert {r["length"]: r["scored_through"] for r in later} == {"3d": "2027-01-06", "1w": "2027-01-08"}
    assert daily.evening(tmp_path, at("2027-01-08T17:30"), get, quiet) == []
    assert len(daily.results(tmp_path)) == 180


def test_evening_waits_for_missing_prices(tmp_path, monkeypatch, market):
    morning(tmp_path, monkeypatch, market)
    some = lambda s, start: {x: market[x] for x in s[:40]}
    assert daily.evening(tmp_path, at("2027-01-04T16:30"), some, lambda *_: None) == []
    out = daily.evening(tmp_path, at("2027-01-20T16:30"), some, lambda *_: None)
    assert out[0]["length"] == "1d" and len(out[0]["missing"]) == 20


# ---- learning ---------------------------------------------------------------------

def live_rows(n_days, news_strength, seed=3):
    rng, out = np.random.default_rng(seed), []
    d = [x for x in pd.bdate_range("2027-01-04", periods=n_days + 20) if days.is_trading_day(x.date())][:n_days]
    for day in d:
        x, news = rng.normal(size=(100, len(mdl.FEATURES))), rng.choice([-1.0, 0.0, 1.0], 100)
        ret = news_strength * news + rng.normal(size=100)
        t = pd.DataFrame(x, columns=[f"x_{f}" for f in mdl.FEATURES])
        for k in mdl.EVIDENCE:
            t[f"e_{k}"] = news if k == "news_web" else 0.0
        out.append(t.assign(day=str(day.date()), length="1d", symbol=[f"T{i}" for i in range(100)], ret=ret, p=0.5 + 0.01 * news,
                            top=np.arange(100) < 10, group="news", sector="", state="", version=1, move=0.0, z=0.0))
    return pd.concat(out, ignore_index=True)


def test_learning_keeps_what_helps_on_unseen_days():
    new, notes = learn.improve(live_rows(90, 0.8), blank_model())
    ev = next(n for n in notes if n["length"] == "1d" and n["change"] == "evidence")
    assert ev["better"] and new["lengths"]["1d"]["evidence"]["weights"]["news_web"] > mdl.EVIDENCE["news_web"]
    assert new["lengths"]["3m"] == blank_model()["lengths"]["3m"]


def test_learning_rejects_noise_and_too_few_days():
    def weight_after(start, seed):
        model = blank_model()
        model["lengths"]["1d"]["price"]["coef"] = [0.0] * (len(mdl.FEATURES) + 1)
        model["lengths"]["1d"]["evidence"]["weights"] = {k: start for k in mdl.EVIDENCE}
        return learn.improve(live_rows(90, 0.0, seed), model)[0]["lengths"]["1d"]["evidence"]["weights"]["news_web"]
    # News means nothing in these days. Weights that already say so stay; a wrong one may only shrink.
    assert [weight_after(0.0, s) for s in range(8)] == [0.0] * 8
    assert all(abs(weight_after(0.1, s)) <= 0.1 for s in range(8))
    new, notes = learn.improve(live_rows(12, 0.8), blank_model())
    assert new == blank_model() and all(n["change"] is None for n in notes)


def test_judging_days_come_after_training_and_after_the_last_change():
    rows = live_rows(90, 0.0)
    train, test = learn.split(rows, "1d", None)
    assert train["day"].max() < test["day"].min()
    seen = sorted(rows["day"].unique())[70]
    assert learn.split(rows, "1d", seen)[1]["day"].min() > seen


def test_what_was_learned_reaches_layer_2():
    model = blank_model()
    assert set(mdl.source_multipliers("medium", model).values()) == {1.0}
    model["lengths"]["1m"]["evidence"]["weights"].update(news_web=-0.05, analysts=0.06)
    m = mdl.source_multipliers("medium", model)
    assert m["news_web"] == 0 and m["analysts"] == 1.5
    ok = lambda name, score, **d: evidence.Evidence(name, "ok", score, d)
    ev = {"technicals": ok("technicals", None, calibrated_probability=0.6), "news_web": ok("news_web", 1.0)}
    assert evidence.confidence(ev, "medium", {})["confidence"] > evidence.confidence(ev, "medium", m)["confidence"] == 0.6


def test_weekly_writes_the_lesson_once(tmp_path, monkeypatch):
    mdl.save(blank_model(), tmp_path / "model.json")
    monkeypatch.setattr(daily, "results", lambda folder: live_rows(90, 0.8))
    lessons = tmp_path / "lessons.md"
    now = at("2027-05-14T16:30")
    scoreboard.add_why("2027-05-12", "T1", "1d", "news", "guidance cut", tmp_path)
    assert learn.weekly(tmp_path, now, lessons, None, lambda *_: None)["version"] == 2
    assert learn.weekly(tmp_path, now, lessons, None, lambda *_: None) is None
    assert json.loads((tmp_path / "model.json").read_text())["version"] == 2 and (tmp_path / "models" / "v2.json").exists()
    text = lessons.read_text()
    assert "news and evidence weights adopted" in text and "news_web at 1d" in text


# ---- scoreboard and Layer 4 ----------------------------------------------------------

def test_sources_are_judged_only_after_enough_days():
    assert scoreboard.sources(live_rows(10, 2.0)) == []
    s = scoreboard.sources(live_rows(30, 2.0))
    assert [x["source"] for x in s] == ["news_web"] and s[0]["right"] > .8 and s[0]["t"] > 5
    assert all(abs(x["t"]) < 3.5 for seed in range(5) for x in scoreboard.sources(live_rows(30, 0.0, seed)))


def test_scoreboard_compares_with_always_up():
    d = np.repeat(["a", "b"], 20)
    ret = np.tile(np.r_[np.ones(15), -np.ones(5)], 2)
    s = headstart.score_days(d, np.where(ret > 0, 0.6, 0.4), ret, 10)
    assert s["all"].tolist() == [1, 1] and s["up"].tolist() == [0.75, 0.75] and s["money"].iloc[0] == pytest.approx(0.9)
    assert scoreboard.ready({})["1d"] == ["no results yet"]
    good = dict(days=80, top_right=.78, top_said=.7, always_up_right=.55, top_money_pct=.4)
    assert scoreboard.ready({k: good for k in LENGTHS}) == {k: [] for k in LENGTHS}
    assert scoreboard.ready({"1d": {**good, "always_up_right": .8}})["1d"] == ["no better than always guessing up"]
    with pytest.raises(ValueError):
        scoreboard.add_why("2027-01-04", "X", "1d", "vibes", "")


def test_layer_4_stays_shut_until_opened_then_uses_all_three_layers(tmp_path, monkeypatch, market):
    today = date(2027, 1, 4)
    args = (None, {}, {"kinds": {}}, [], PortfolioState())
    with pytest.raises(ValueError, match="closed"):
        final.run(*args, today=today, folder=tmp_path)
    assert final.open_gate(today, tmp_path)["1w"] == ["no results yet"]
    with pytest.raises(ValueError, match="No locked forecasts"):
        final.run(*args, today=today, folder=tmp_path)
    day = morning(tmp_path, monkeypatch, market)
    picks = final.shortlist(day)
    got = {}

    def fake_engine(profile, params, opt, states, held, names, quotes, today, call, option, log):
        got["names"] = names
        got["stock"] = [call(s, "medium", params, profile, {}, None) for s in names]
        got["options"] = option(names, opt, profile, today)
        return {"calls": []}
    monkeypatch.setattr(final.engine, "run", fake_engine)
    stock = lambda s, h, *a: {"symbol": s, "horizon": h, "status": "trade", "note": "ok"}
    option = lambda syms, *a, **k: [{"symbol": s, "direction": d, "note": "paper"} for s in syms for d in ("up", "down")]
    r = final.run(*args, today=today, folder=tmp_path, stock=stock, option=option)
    assert r["layer"] == 4
    assert {c["symbol"] for c in got["stock"] if c["status"] == "trade"} == set(picks["medium"])
    assert all("trained model" in c["note"] for c in got["stock"] if c["status"] == "trade")
    assert all(c["direction"] == picks["short"][c["symbol"]]["call"] for c in got["options"])
    assert len(got["options"]) == len(picks["short"])
    final.close_gate(tmp_path)
    assert final.opened(tmp_path) is None
