"""Hard limits from the investor profile that every forecast must pass before it is shown.

Layer 3 builds a TradeIdea for each forecast and calls check(). A "block" violation means
the forecast is hidden; a "warn" is shown next to it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from .schema import Profile


@dataclass
class TradeIdea:
    ticker: str
    sector: str
    horizon: str                    # short | medium | long
    direction: str                  # up | down | flat
    confidence: float               # calibrated, 0..1
    proposed_weight_pct: float = 0  # share of portfolio the idea would take
    uses_options: bool = False
    uses_margin: bool = False
    is_hedge: bool = False
    sells_options: bool = False
    entry_price: float | None = None
    target_price: float | None = None
    stop_loss_price: float | None = None


@dataclass
class PortfolioState:
    """Percentages only: the agent never needs dollar amounts to check limits."""
    position_pct: dict[str, float] = field(default_factory=dict)  # ticker -> % of portfolio
    sector_pct: dict[str, float] = field(default_factory=dict)    # sector -> % of portfolio
    cash_pct: float = 0.0


@dataclass
class Violation:
    rule: str
    severity: str  # block | warn
    message: str


def check(idea: TradeIdea, profile: Profile, portfolio: PortfolioState | None = None,
          today: date | None = None) -> list[Violation]:
    today = today or date.today()
    portfolio = portfolio or PortfolioState()
    out: list[Violation] = []
    ticker, sector = idea.ticker.upper(), idea.sector.lower()

    if ticker in profile.excluded_tickers:
        out.append(Violation("excluded_ticker", "block", f"{ticker} is on your exclusion list"))
    if sector in profile.excluded_sectors:
        out.append(Violation("excluded_sector", "block", f"{sector} is an excluded sector"))
    if idea.uses_options and not profile.options_allowed:
        out.append(Violation("options", "block", "options are not allowed in your profile"))
    if idea.uses_options and not idea.is_hedge:
        if profile.options_use != "short_term":
            out.append(Violation("options_use", "block", "your profile allows options for hedging only"))
        elif idea.horizon != "short":
            out.append(Violation("options_use", "block", "options are for short-term calls; use the stock here"))
        if idea.proposed_weight_pct > profile.max_option_premium_pct:
            out.append(Violation("option_premium", "block", f"the premium is {idea.proposed_weight_pct:.1f}% of the "
                                 f"portfolio; your cap is {profile.max_option_premium_pct:g}%"))
    if idea.sells_options:
        out.append(Violation("sells_options", "block", "only bought calls and puts are allowed: a sold option can "
                             "lose more than it cost"))
    if idea.uses_margin and not profile.margin_allowed:
        out.append(Violation("margin", "block", "margin is not allowed in your profile"))
    if idea.horizon not in profile.horizons:
        out.append(Violation("horizon", "block", f"unknown horizon {idea.horizon!r}"))
        return out
    if idea.confidence < profile.min_confidence_to_show:
        out.append(Violation("confidence", "block",
                             f"confidence {idea.confidence:.0%} is below your minimum {profile.min_confidence_to_show:.0%}"))

    if idea.direction == "up" and idea.proposed_weight_pct:
        new_pos = portfolio.position_pct.get(ticker, 0) + idea.proposed_weight_pct
        if new_pos > profile.max_position_pct:
            out.append(Violation("position_size", "block",
                                 f"{ticker} would be {new_pos:.1f}% of the portfolio; your cap is {profile.max_position_pct:g}%"))
        new_sector = portfolio.sector_pct.get(sector, 0) + idea.proposed_weight_pct
        if new_sector > profile.max_sector_pct:
            out.append(Violation("sector_size", "block",
                                 f"{sector} would be {new_sector:.1f}% of the portfolio; your cap is {profile.max_sector_pct:g}%"))
        cash_after = portfolio.cash_pct - idea.proposed_weight_pct
        floor = profile.emergency_cash_pct + profile.cash_buffer_pct
        if cash_after < 0 and portfolio.cash_pct and not profile.margin_allowed:
            out.append(Violation("needs_margin", "block",
                                 f"cash is {portfolio.cash_pct:.0f}% of the portfolio, so this would be bought on margin, "
                                 "which your profile does not allow"))
        elif portfolio.cash_pct and cash_after < floor:
            out.append(Violation("cash_floor", "warn",
                                 f"cash would fall to {cash_after:.1f}%, below your {floor:g}% floor"))

    # Every up or down call is a trade plan: entry, target and stop, stop no wider than the profile's.
    if idea.direction in ("up", "down"):
        levels = (idea.entry_price, idea.target_price, idea.stop_loss_price)
        if any(v is None or v <= 0 for v in levels):
            out.append(Violation("trade_levels", "block", "an up or down call needs an entry, a target and a stop loss"))
        else:
            entry, target, stop = levels
            risk = abs(entry - stop) / entry * 100
            reward = abs(target - entry) / entry * 100
            ordered = stop < entry < target if idea.direction == "up" else target < entry < stop
            if not ordered:
                out.append(Violation("trade_levels", "block", "target and stop are on the wrong side of the entry"))
            elif risk > profile.stop_loss_pct + 0.01:
                out.append(Violation("stop_too_wide", "block",
                                     f"the stop is {risk:.1f}% from entry; your limit is {profile.stop_loss_pct:g}%"))
            elif reward < risk:
                out.append(Violation("reward_risk", "warn",
                                     f"the target pays {reward:.1f}% against a {risk:.1f}% risk; "
                                     f"it must hit more than {risk / (risk + reward):.0%} of the time to break even"))

    # Money needed before this horizon ends should not be tied up in it.
    horizon_end = today + timedelta(days=profile.horizons[idea.horizon].max_days)
    due = [w for w in profile.withdrawals if today <= w.when <= horizon_end]
    if due and idea.direction == "up":
        needed = sum(w.share_pct for w in due) + profile.emergency_cash_pct
        if portfolio.cash_pct < needed:
            first = min(w.when for w in due)
            out.append(Violation("withdrawal", "warn",
                                 f"{needed:g}% is needed in cash by {first:%Y-%m}, before this {idea.horizon}-term call ends; "
                                 f"cash is {portfolio.cash_pct:g}%"))
    return out


def blocked(violations: list[Violation]) -> bool:
    return any(v.severity == "block" for v in violations)
