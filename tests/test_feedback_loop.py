from datetime import date, timedelta

import pytest

from forecaster.memory.feedback import (
    Calibrator, brier_score, category_weights, reason_reliability, summary_markdown, trade_stats,
)
from forecaster.memory.forecast_log import Forecast, ForecastLog, Reason, stop_loss_for

D0 = date(2026, 12, 1)


def make(log, ticker="AAPL", direction="up", conf=0.7, horizon="short", days=10, reasons=None):
    reasons = reasons or [Reason("technical", "RSI oversold", "bullish"),
                          Reason("news", "strong earnings beat", "bullish")]
    levels = {"up": (100.0, 120.0, 80.0), "down": (100.0, 80.0, 120.0)}.get(direction, (None, None, None))
    fc = Forecast(ticker, horizon, D0, D0 + timedelta(days=days), 100.0, direction, 2, 8, conf, conf, reasons,
                  entry_price=levels[0], target_price=levels[1], stop_loss_price=levels[2])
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


# ---- entry, target and stop ------------------------------------------------

def trade(log, direction="up", entry=130.0, target=155.0, stop=None, horizon="medium"):
    stop = stop if stop is not None else stop_loss_for(entry, direction, 20)
    fc = Forecast("NVDA", horizon, D0, D0 + timedelta(days=60), entry, direction, 5, 20, 0.6, 0.6,
                  [Reason("technical", "weekly R1 at 155", "bullish" if direction == "up" else "bearish")],
                  entry_price=entry, target_price=target, stop_loss_price=stop)
    log.add_forecast(fc)
    return fc


def test_default_stop_is_20_pct():
    assert stop_loss_for(130.0, "up", 20) == 104.0
    assert stop_loss_for(130.0, "down", 20) == 156.0


def test_trade_needs_levels_on_the_right_side(log):
    with pytest.raises(ValueError, match="entry_price, target_price and stop_loss_price"):
        log.add_forecast(Forecast("NVDA", "short", D0, D0 + timedelta(days=5), 130, "up", 1, 5, 0.6, 0.6,
                                  [Reason("news", "x", "bullish")]))
    with pytest.raises(ValueError, match="stop_loss_price < entry_price < target_price"):
        trade(log, target=120.0)
    with pytest.raises(ValueError, match="target_price < entry_price < stop_loss_price"):
        trade(log, direction="down", target=150.0)
    flat = make(log, direction="flat")  # a flat call is not a trade and needs no levels
    assert flat.entry_price is None


def test_reward_risk_and_breakeven(log):
    fc = trade(log)  # +19.2% to target, -20% to stop
    assert fc.reward_pct == pytest.approx(19.23, abs=0.01) and fc.risk_pct == pytest.approx(20.0)
    assert fc.breakeven_win_rate == pytest.approx(20 / 39.23, abs=0.001)


def test_target_hit_resolves_at_target(log):
    fc = trade(log)
    log.add_checkpoint(fc.id, D0 + timedelta(days=7), 140.0, low=131.0, high=142.0)
    assert log.state()[fc.id].is_open
    log.add_checkpoint(fc.id, D0 + timedelta(days=14), 152.0, low=145.0, high=156.5)
    st = log.state()[fc.id]
    assert st.exit_reason == "hit_target" and st.final_price == 155.0
    assert st.trade_return_pct == pytest.approx(19.23, abs=0.01) and st.direction_hit


def test_stop_hit_and_gap_through_stop(log):
    fc = trade(log)
    log.add_checkpoint(fc.id, D0 + timedelta(days=7), 110.0, low=103.0, high=118.0)
    st = log.state()[fc.id]
    assert st.exit_reason == "hit_stop" and st.final_price == 104.0 and st.trade_return_pct == pytest.approx(-20.0)
    gap = trade(log)
    log.add_checkpoint(gap.id, D0 + timedelta(days=7), 95.0, low=92.0, high=99.0)  # whole day below the stop
    assert log.state()[gap.id].final_price == 99.0


def test_bar_touching_both_assumes_stop(log):
    fc = trade(log)
    log.add_checkpoint(fc.id, D0 + timedelta(days=7), 130.0, low=100.0, high=160.0)
    assert log.state()[fc.id].exit_reason == "hit_stop"


def test_short_trade_returns_are_inverted(log):
    fc = trade(log, direction="down", target=110.0)  # stop 156
    log.add_checkpoint(fc.id, D0 + timedelta(days=7), 112.0, low=109.0, high=125.0)
    st = log.state()[fc.id]
    assert st.exit_reason == "hit_target" and st.trade_return_pct == pytest.approx(15.38, abs=0.01)


def test_expired_trade_and_trade_stats(log):
    win, loss, flat_exit = trade(log), trade(log), trade(log)
    log.add_checkpoint(win.id, D0 + timedelta(days=5), 150, low=140, high=156)    # +19.2%
    log.add_checkpoint(loss.id, D0 + timedelta(days=5), 105, low=100, high=120)   # -20%
    st = log.resolve(flat_exit.id, D0 + timedelta(days=60), 143.0)                  # +10%, expired
    assert st.exit_reason == "expired" and st.trade_return_pct == pytest.approx(10.0)
    ts = trade_stats(list(log.state().values()))
    assert (ts.trades, ts.wins, ts.hit_target, ts.hit_stop, ts.expired) == (3, 2, 1, 1, 1)
    assert ts.expectancy_pct == pytest.approx((19.23 - 20 + 10) / 3, abs=0.01) and ts.net_positive
    md = summary_markdown(list(log.state().values()), D0 + timedelta(days=60))
    assert "Expectancy per trade" in md and "positive" in md


def test_old_log_lines_still_load(log):
    log.path.write_text('{"event": "forecast_created", "ticker": "AAPL", "horizon": "short", '
                        '"created_on": "2026-12-01", "target_date": "2026-12-05", "price_at_forecast": 100.0, '
                        '"direction": "flat", "move_low_pct": -1, "move_high_pct": 1, "raw_confidence": 0.6, '
                        '"confidence": 0.6, "reasons": [{"category": "news", "claim": "x", '
                        '"expected_effect": "neutral", "weight": 1.0, "source": "", "id": "r1"}], '
                        '"sector": "", "id": "old1"}\n'
                        '{"event": "resolved", "forecast_id": "old1", "on": "2026-12-05", "price": 100.5}\n')
    st = log.state()["old1"]
    assert st.exit_reason == "expired" and st.trade_return_pct is None
