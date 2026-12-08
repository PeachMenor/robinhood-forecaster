import shutil
from datetime import date
from pathlib import Path

import pytest

from forecaster.cli import TEMPLATES, init
from forecaster.context.constraints import PortfolioState, TradeIdea, blocked, check
from forecaster.context.schema import ContextError, load_profile


@pytest.fixture
def ctx(tmp_path: Path) -> Path:
    d = tmp_path / "context"
    shutil.copytree(TEMPLATES, d)
    return d


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, old
    path.write_text(text.replace(old, new, 1))


def test_templates_load(ctx):
    p = load_profile(ctx)
    assert p.risk_score == 5
    assert sum(h.allocation_pct for h in p.horizons.values()) == 100
    assert p.horizon_for_days(10) == "short"
    assert p.horizon_for_days(90) == "medium"
    assert p.horizon_for_days(400) == "long"


def test_missing_file_reported(ctx):
    (ctx / "horizons.md").unlink()
    with pytest.raises(ContextError, match="horizons.md"):
        load_profile(ctx)


def test_collects_all_problems(ctx):
    edit(ctx / "risk_tolerance.md", "risk_score: 5", "risk_score: 11")
    edit(ctx / "horizons.md", "allocation_pct: 50", "allocation_pct: 60")
    edit(ctx / "hedging_policy.md", "[cash, defensive_sectors]", "[cash, protective_puts]")
    with pytest.raises(ContextError) as e:
        load_profile(ctx)
    text = str(e.value)
    assert "risk_score" in text and "add up to 100" in text and "protective_puts" in text


def test_withdrawals_parse(ctx):
    edit(ctx / "withdrawal_timeline.md", "withdrawals: []",
         'withdrawals:\n  - {when: "2027-03", share_pct: 15, purpose: tuition}')
    p = load_profile(ctx)
    assert p.withdrawals[0].when == date(2027, 3, 1)


def test_constraints(ctx):
    edit(ctx / "investment_interests.md", "excluded_tickers: []", "excluded_tickers: [xyz]")
    p = load_profile(ctx)
    ok = TradeIdea("AAPL", "technology", "medium", "up", 0.7, proposed_weight_pct=5, entry_price=130, target_price=160, stop_loss_price=104)
    assert check(ok, p) == []
    assert blocked(check(TradeIdea("xyz", "technology", "short", "up", 0.7), p))
    assert blocked(check(TradeIdea("AAPL", "technology", "short", "up", 0.5), p))  # below min confidence
    assert blocked(check(TradeIdea("AAPL", "technology", "short", "up", 0.7, uses_options=True), p))
    port = PortfolioState(position_pct={"AAPL": 8}, sector_pct={"technology": 20}, cash_pct=30)
    rules = {v.rule for v in check(ok, p, port)}
    assert "position_size" in rules  # 8 + 5 > 10


def test_withdrawal_warning(ctx):
    edit(ctx / "withdrawal_timeline.md", "withdrawals: []",
         'withdrawals:\n  - {when: "2027-03", share_pct: 20}')
    p = load_profile(ctx)
    idea = TradeIdea("MSFT", "technology", "long", "up", 0.7, entry_price=130, target_price=160, stop_loss_price=104)
    v = check(idea, p, PortfolioState(cash_pct=10), today=date(2026, 12, 7))
    assert [x.rule for x in v] == ["withdrawal"] and v[0].severity == "warn"
    # A short-term call ends before the withdrawal, so no warning.
    assert check(TradeIdea("MSFT", "technology", "short", "up", 0.7, entry_price=130, target_price=160, stop_loss_price=104), p,
                 PortfolioState(cash_pct=10), today=date(2026, 12, 7)) == []


def test_trade_levels(ctx):
    p = load_profile(ctx)
    assert p.stop_loss_pct == 20
    idea = lambda d, e, t, s: TradeIdea("NVDA", "technology", "short", d, 0.7,
                                        entry_price=e, target_price=t, stop_loss_price=s)
    assert [v.rule for v in check(TradeIdea("NVDA", "technology", "short", "up", 0.7), p)] == ["trade_levels"]
    assert [v.rule for v in check(idea("up", 130, 120, 104), p)] == ["trade_levels"]   # target below entry
    assert [v.rule for v in check(idea("up", 130, 200, 90), p)] == ["stop_too_wide"]   # 30.8% stop
    warn = check(idea("up", 130, 140, 104), p)                                          # +7.7% vs -20%
    assert [v.rule for v in warn] == ["reward_risk"] and warn[0].severity == "warn"
    assert check(idea("down", 130, 100, 156), p) == []
    assert check(TradeIdea("NVDA", "technology", "short", "flat", 0.7), p) == []      # no trade, no levels


def test_init_never_overwrites(tmp_path):
    made = init(tmp_path / "private")
    assert len(made) == 11
    (tmp_path / "private/context/risk_tolerance.md").write_text("mine")
    assert init(tmp_path / "private") == []
    assert (tmp_path / "private/context/risk_tolerance.md").read_text() == "mine"
