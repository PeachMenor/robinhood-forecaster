"""The blind test must not be able to see past its cutoff, and a lock must stay a lock."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from forecaster.knowledge import blind


def daily(n=6200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2003-01-01", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(3e-4, .01, n)))
    o = np.r_[100, c[:-1]] * (1 + rng.normal(0, .002, n))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.004, "Low": np.minimum(o, c) * .996, "Close": c}, index=idx)


@pytest.fixture
def world(monkeypatch, tmp_path):
    state = {"df": daily(), "ends": []}

    def fetch(symbol, end=None):
        state["ends"].append(end)
        df = state["df"] if symbol != "^VIX" else state["df"] * 0 + 18
        return df[df.index <= pd.Timestamp(end)] if end else df
    monkeypatch.setattr(blind, "fetch", fetch)
    monkeypatch.setattr(blind, "BLIND_DIR", tmp_path)
    monkeypatch.setattr(blind, "RIDGE", [100])
    monkeypatch.setattr(blind, "VOL_BLEND", [0.5])
    return state


CUT = date(2025, 12, 31)


def test_lock_only_reads_up_to_the_cutoff(world, tmp_path):
    a = blind.lock("SPY", CUT, 3)
    assert world["ends"] == [CUT, CUT] and a["last_bar_used"] <= str(CUT)
    assert [f["month"] for f in a["forecast"]["candles"]] == ["2026-01", "2026-02", "2026-03"]
    for f in a["forecast"][a["main"]]:
        assert f["low"] <= min(f["open"], f["close"]) <= max(f["open"], f["close"]) <= f["high"]
    with pytest.raises(ValueError, match="Already locked"):
        blind.lock("SPY", CUT, 3)


def test_reveal_needs_an_untouched_lock(world, tmp_path):
    with pytest.raises(ValueError, match="before looking"):
        blind.reveal("SPY", CUT)
    d = blind.lock("SPY", CUT, 3)
    out = blind.reveal("SPY", CUT, today=date(2026, 3, 15))
    assert out["unfinished"] == ["2026-03"] and out["one_shot"]["drift"]["score"]["months"] == 2
    d["forecast"]["candles"][0]["close"] += 1
    (tmp_path / f"SPY_{CUT}.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="changed after"):
        blind.reveal("SPY", CUT)


def test_signals_and_forecasts_ignore_the_future():
    df = daily()
    vix = df["Close"] * 0 + 18
    full, cut = blind.table(df, vix), blind.table(df[df.index <= "2020-04-30"], vix)
    pd.testing.assert_frame_equal(full.loc[:"2020-04"], cut)          # month ends mid-week
    i = len(cut) - 1
    for h in (1, 3):
        assert blind._fit_predict(full, i, h, blind.CANDLES, 100, .5) == blind._fit_predict(cut, i, h, blind.CANDLES, 100, .5)
