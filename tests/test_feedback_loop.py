from datetime import date, timedelta

import pytest

from forecaster.memory.feedback import (
    Calibrator, brier_score, category_weights, reason_reliability, summary_markdown,
)
from forecaster.memory.forecast_log import Forecast, ForecastLog, Reason

D0 = date(2026, 12, 1)


def make(log, ticker="AAPL", direction="up", conf=0.7, horizon="short", days=10, reasons=None):
    reasons = reasons or [Reason("technical", "RSI oversold", "bullish"),
                          Reason("news", "strong earnings beat", "bullish")]
    fc = Forecast(ticker, horizon, D0, D0 + timedelta(days=days), 100.0, direction, 2, 8, conf, conf, reasons)
    log.add_forecast(fc)
    return fc


@pytest.fixture
def log(tmp_path):
    return ForecastLog(tmp_path / "forecast_log.jsonl")


def test_lifecycle_and_outcome(log):
    fc = make(log)
    assert [s.forecast.id for s in log.due_for_checkpoint(D0 + timedelta(days=1))] == [fc.id]
    cp = log.add_checkpoint(fc.id, D0 + timedelta(days=1), 103.0, "gap up")
    assert cp.return_pct == pytest.approx(3.0)
    assert log.due_for_checkpoint(D0 + timedelta(days=1)) == []
    tech, news = fc.reasons
    log.check_reason(fc.id, tech.id, D0 + timedelta(days=2), "confirmed", "RSI back to 45")
    log.check_reason(fc.id, news.id, D0 + timedelta(days=2), "contradicted", "guidance cut overshadowed beat")
    log.check_reason(fc.id, news.id, D0 + timedelta(days=5), "confirmed", "analysts raised targets")
    assert log.due_for_resolution(D0 + timedelta(days=9)) == []
    st = log.resolve(fc.id, D0 + timedelta(days=10), 105.0)
    assert st.direction_hit and st.in_range and st.realized_return_pct == pytest.approx(5.0)
    assert st.outcome == "right_for_right_reasons"  # latest news verdict wins
    with pytest.raises(ValueError):
        log.add_checkpoint(fc.id, D0 + timedelta(days=11), 106.0)


def test_right_for_wrong_reasons(log):
    fc = make(log)
    for r in fc.reasons:
        log.check_reason(fc.id, r.id, D0 + timedelta(days=3), "contradicted", "did not happen")
    assert log.resolve(fc.id, D0 + timedelta(days=10), 101.0).outcome == "right_for_wrong_reasons"


def test_flat_band_and_down(log):
    flat = make(log, direction="flat", horizon="medium", days=60)
    down = make(log, direction="down", days=10)
    assert log.resolve(flat.id, D0 + timedelta(days=60), 102.5).direction_hit  # within 3%
    assert not log.resolve(down.id, D0 + timedelta(days=10), 100.5).direction_hit


def test_validation(log):
    with pytest.raises(ValueError, match="reason"):
        make(log, reasons=[Reason("astrology", "x", "bullish")])
    fc = make(log)
    with pytest.raises(KeyError):
        log.check_reason(fc.id, "nope", D0, "confirmed", "")


def test_log_is_append_only(log):
    fc = make(log)
    before = log.path.read_text()
    log.add_checkpoint(fc.id, D0 + timedelta(days=1), 99.0)
    assert log.path.read_text().startswith(before)


def test_calibration_learns_overconfidence(log):
    # 40 forecasts at 80% raw confidence; only half are right.
    for i in range(40):
        fc = make(log, conf=0.8)
        log.resolve(fc.id, D0 + timedelta(days=10), 101.0 if i % 2 == 0 else 99.0)
    states = list(log.state().values())
    cal = Calibrator().fit(states)
    adjusted = cal.adjust(0.82, "short")
    assert 0.5 < adjusted < 0.65           # pulled down toward the observed 50%
    assert cal.adjust(0.82, "long") == 0.82  # no long-horizon history: unchanged
    assert brier_score(states) == pytest.approx(0.34)


def test_small_samples_barely_move(log):
    fc = make(log, conf=0.8)
    log.resolve(fc.id, D0 + timedelta(days=10), 90.0)
    assert Calibrator().fit(list(log.state().values())).adjust(0.8, "short") > 0.7


def test_reason_reliability_and_weights(log):
    for i in range(20):
        fc = make(log)
        tech, news = fc.reasons
        log.check_reason(fc.id, tech.id, D0 + timedelta(days=2), "confirmed", "held")
        log.check_reason(fc.id, news.id, D0 + timedelta(days=2), "contradicted", "faded")
        log.resolve(fc.id, D0 + timedelta(days=10), 104.0)
    states = list(log.state().values())
    rel = reason_reliability(states)
    assert rel["technical"].confirm_rate == 1.0 and rel["news"].confirm_rate == 0.0
    w = category_weights(states)
    assert w["technical"] > 1.0 > w["news"]
    md = summary_markdown(states, today=D0)
    assert "| technical |" in md and "Brier" in md
