"""How much risk each kind of call may take, and how big each call is.

The mix: short-term ideas are bought calls and puts, medium and long-term ideas are stocks, in the
shares set in horizons.md. That is the full-risk mix. Each part then has to earn it: weak test
results or a weak live record cut it, and what is cut stays in cash.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..context.constraints import PortfolioState, TradeIdea, check
from ..context.schema import Profile
from ..memory import feedback

MIN_LIVE, SOLID_LIVE = 5, 10      # closed calls before the live record cuts risk a little, or a lot
MIN_PROFIT_FACTOR = 1.2           # won / lost; under this the margin does not cover bad luck
CALM_VOL = 40.0                   # a stock moving more than this a year gets a smaller size
TIERS = [(35.0, "steady"), (60.0, "growth"), (float("inf"), "speculative")]


@dataclass
class Sleeve:
    horizon: str
    full_pct: float               # share of the portfolio at full risk
    factor: float = 1.0           # 1 full risk .. 0 paper only
    why: list[str] = field(default_factory=list)

    @property
    def target_pct(self) -> float:
        return round(self.full_pct * self.factor, 1)

    @property
    def paper(self) -> bool:
        return self.factor == 0

    def cut(self, to: float, why: str) -> None:
        self.factor = round(self.factor * to, 3)
        self.why.append(why)


def tier(vol: float) -> str:
    return next(name for top, name in TIERS if vol < top)


def sleeves(profile: Profile, params: dict, options_result: dict | None, states: list) -> dict[str, Sleeve]:
    investable = 100 - profile.emergency_cash_pct - profile.cash_buffer_pct
    down = feedback.portfolio_drawdown(states)
    out = {}
    for h, spec in profile.horizons.items():
        s = Sleeve(h, round(investable * spec.allocation_pct / 100, 1))
        if h == "short":
            kinds = (options_result or {}).get("kinds", {})
            if not options_result:
                s.cut(0, "calls and puts have not been tested yet")
            elif not any(k["passed"] for k in kinds.values()):
                s.cut(0, "neither calls nor puts made reliable money in the test, so they are tracked on paper")
        else:
            hp = params["horizons"].get(h)
            if not hp or not hp["met"]:
                s.cut(0, "this horizon failed its backtest")
            else:
                last = hp["folds"][-1]
                if last["win_rate"] is not None and last["win_rate"] <= last["all_win_rate"]:
                    s.cut(0.5, f"in the latest test period its picks won {last['win_rate']:.0%}, no better than "
                               f"every trade ({last['all_win_rate']:.0%})")
        live = feedback.trade_stats([x for x in states if x.forecast.horizon == h], mode=None)   # paper counts too
        if live and live.trades >= MIN_LIVE:
            if live.expectancy_pct <= 0:
                s.cut(0.25 if live.trades >= SOLID_LIVE else 0.5,
                      f"its {live.trades} closed calls lost money on average ({live.expectancy_pct:+.1f}%)")
            elif live.trades >= SOLID_LIVE and live.profit_factor is not None and live.profit_factor < MIN_PROFIT_FACTOR:
                s.cut(0.5, f"its profit margin is thin: {live.profit_factor:.2f} won for every 1 lost")
        if down >= profile.max_portfolio_drawdown_pct:
            s.cut(0, f"closed calls are down {down:.0f}% of the portfolio, your limit")
        elif down >= profile.hedge_trigger_drawdown_pct:
            s.cut(0.5, f"closed calls are down {down:.0f}% of the portfolio, past your hedge trigger")
        out[h] = s
    return out


def size(call: dict, sleeve: Sleeve, profile: Profile) -> float:
    """Percent of the portfolio before the shared limits. A stop costs about risk_score/4 % at most."""
    if sleeve.paper:
        return 0.0
    if call["instrument"] != "stock":
        return round(profile.max_option_premium_pct * sleeve.factor, 1)
    budget = profile.risk_score * 0.25 * sleeve.factor
    by_risk = budget / call["levels"]["risk_pct"] * 100
    return min(by_risk * min(1.0, CALM_VOL / max(call["volatility_pct"], 1)), profile.max_position_pct)


def allocate(calls: list[dict], sl: dict[str, Sleeve], profile: Profile, held: PortfolioState, today=None) -> dict:
    """Fill the mix, best expected value first, inside every limit. Changes `calls` in place.
    A call that only lacks cash keeps its size and is marked unfunded."""
    pos, sec = dict(held.position_pct), dict(held.sector_pct)
    used = {h: 0.0 for h in sl}
    spec_cap, spec = profile.risk_score * 4.0, 0.0
    cash = held.cash_pct
    for c in sorted(calls, key=lambda c: -(c.get("expected_value_pct") or 0)):
        c["tier"] = "speculative" if c["instrument"] != "stock" else tier(c["volatility_pct"])
        want = 0.0
        if c["status"] == "trade":
            want = min(size(c, sl[c["horizon"]], profile), sl[c["horizon"]].target_pct - used[c["horizon"]])
            if c["tier"] == "speculative":
                want = min(want, spec_cap - spec)
            if c["direction"] == "up":
                want = min(want, profile.max_position_pct - pos.get(c["symbol"], 0),
                           profile.max_sector_pct - sec.get(c["sector"].lower(), 0))
            want = max(0.0, int(want * 2) / 2)
        c["size_pct"] = want
        lv = c["levels"]
        idea = TradeIdea(c["symbol"], c["sector"], c["horizon"], c["direction"], c["confidence"], want,
                         uses_options=c["instrument"] != "stock", entry_price=lv["entry"], target_price=lv["target"],
                         stop_loss_price=lv["stop"])
        found = check(idea, profile, PortfolioState(pos, sec, cash), today)
        if c["status"] == "paper":
            found = [v for v in found if v.rule not in ("confidence", "reward_risk")]
        c["warnings"] = [v.message for v in found if v.severity == "warn"]
        blocks = [v for v in found if v.severity == "block"]
        c["blocks"] = [v.message for v in blocks]
        if c["status"] != "trade":
            if blocks:
                c["status"] = "blocked"
            continue
        if [v for v in blocks if v.rule != "needs_margin"]:
            c["status"], c["size_pct"] = "blocked", 0.0
        elif not want:
            c["status"] = "no_room"
            c["blocks"].append("a limit on this stock, sector, horizon or on speculative stocks is already full")
        else:
            if blocks:
                c["status"] = "unfunded"
            else:
                cash -= want
            used[c["horizon"]] += want
            spec += want if c["tier"] == "speculative" else 0
            pos[c["symbol"]] = pos.get(c["symbol"], 0) + want
            sec[c["sector"].lower()] = sec.get(c["sector"].lower(), 0) + want
    mix: dict[str, float] = {}
    for c in calls:
        if c["size_pct"]:
            mix[c["tier"]] = mix.get(c["tier"], 0) + c["size_pct"]
    return {"used_pct": used, "by_tier_pct": mix, "new_money_pct": sum(used.values())}
