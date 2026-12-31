"""Load and validate the investor context files (YAML front matter in markdown)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

CONTEXT_FILES = (
    "investor_profile",
    "risk_tolerance",
    "investment_interests",
    "withdrawal_timeline",
    "hedging_policy",
    "return_objectives",
    "horizons",
)
HORIZONS = ("short", "medium", "long")
HEDGES = {"cash", "defensive_sectors", "inverse_etf", "protective_puts"}


class ContextError(ValueError):
    """Raised with every problem found, not just the first."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Context is invalid:\n- " + "\n- ".join(problems))


@dataclass
class HorizonSpec:
    name: str
    min_days: int
    max_days: int
    allocation_pct: float


@dataclass
class Withdrawal:
    when: date  # first day of the month the money is needed
    share_pct: float
    purpose: str = ""


@dataclass
class Profile:
    experience_level: str
    account_types: list[str]
    primary_goal: str
    risk_score: int
    max_portfolio_drawdown_pct: float
    max_position_pct: float
    max_sector_pct: float
    options_allowed: bool
    margin_allowed: bool
    min_confidence_to_show: float
    preferred_sectors: list[str]
    themes: list[str]
    excluded_sectors: list[str]
    excluded_tickers: list[str]
    emergency_cash_pct: float
    withdrawals: list[Withdrawal]
    cash_buffer_pct: float
    hedge_trigger_drawdown_pct: float
    max_hedge_pct: float
    allowed_hedges: list[str]
    target_annual_return_pct: float
    benchmark: str
    priority: str
    horizons: dict[str, HorizonSpec] = field(default_factory=dict)
    stop_loss_pct: float = 20.0   # default stop distance from entry, percent
    options_use: str = "hedging"      # hedging | short_term (short calls may buy calls or puts)
    max_option_premium_pct: float = 2.0   # most of the portfolio one option trade may cost
    min_confidence_to_trade: float = 0.70   # a call becomes a trade only at or above this

    def horizon_for_days(self, days: int) -> str:
        for name, spec in self.horizons.items():
            if spec.min_days <= days <= spec.max_days:
                return name
        raise ValueError(f"No horizon covers {days} days")


def read_front_matter(path: Path) -> dict:
    text = path.read_text()
    if not text.startswith("---"):
        raise ContextError([f"{path.name}: missing YAML front matter"])
    try:
        _, block, _ = text.split("---", 2)
    except ValueError:
        raise ContextError([f"{path.name}: front matter is not closed with ---"])
    data = yaml.safe_load(block) or {}
    if not isinstance(data, dict):
        raise ContextError([f"{path.name}: front matter must be a mapping"])
    return data


def _pct(problems: list[str], name: str, value, lo=0.0, hi=100.0) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not lo <= value <= hi:
        problems.append(f"{name} must be a number between {lo:g} and {hi:g} (got {value!r})")
        return 0.0
    return float(value)


def _list(problems: list[str], name: str, value) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        problems.append(f"{name} must be a list")
        return []
    return [str(v).strip().lower() for v in value]


def _choice(problems: list[str], name: str, value, options: set[str]) -> str:
    if value not in options:
        problems.append(f"{name} must be one of {sorted(options)} (got {value!r})")
    return str(value)


def _bool(problems: list[str], name: str, value) -> bool:
    if not isinstance(value, bool):
        problems.append(f"{name} must be true or false")
        return False
    return value


def load_profile(context_dir: Path | str) -> Profile:
    context_dir = Path(context_dir)
    problems: list[str] = []
    raw: dict[str, dict] = {}
    for name in CONTEXT_FILES:
        path = context_dir / f"{name}.md"
        if not path.exists():
            problems.append(f"missing {path}")
            continue
        try:
            raw[name] = read_front_matter(path)
        except ContextError as e:
            problems.extend(e.problems)
    if problems:
        raise ContextError(problems)

    ip, rt, ii = raw["investor_profile"], raw["risk_tolerance"], raw["investment_interests"]
    wt, hp, ro, hz = raw["withdrawal_timeline"], raw["hedging_policy"], raw["return_objectives"], raw["horizons"]
    p = problems

    risk_score = rt.get("risk_score")
    if not isinstance(risk_score, int) or isinstance(risk_score, bool) or not 1 <= risk_score <= 10:
        p.append(f"risk_score must be a whole number from 1 to 10 (got {risk_score!r})")
        risk_score = 5

    options_allowed = _bool(p, "options_allowed", rt.get("options_allowed"))

    withdrawals: list[Withdrawal] = []
    for i, w in enumerate(wt.get("withdrawals") or []):
        try:
            year, month = str(w["when"]).split("-")[:2]
            when = date(int(year), int(month), 1)
        except (KeyError, ValueError, TypeError):
            p.append(f"withdrawals[{i}].when must look like YYYY-MM")
            continue
        withdrawals.append(
            Withdrawal(when, _pct(p, f"withdrawals[{i}].share_pct", w.get("share_pct")), str(w.get("purpose", "")))
        )

    hedges = _list(p, "allowed_hedges", hp.get("allowed_hedges"))
    for h in hedges:
        if h not in HEDGES:
            p.append(f"allowed_hedges: unknown hedge {h!r}; use {sorted(HEDGES)}")
    if "protective_puts" in hedges and not options_allowed:
        p.append("allowed_hedges includes protective_puts but options_allowed is false")

    horizons: dict[str, HorizonSpec] = {}
    for name in HORIZONS:
        spec = hz.get(name)
        if not isinstance(spec, dict):
            p.append(f"horizons.{name} is missing")
            continue
        horizons[name] = HorizonSpec(
            name, int(spec.get("min_days", 0)), int(spec.get("max_days", 0)),
            _pct(p, f"horizons.{name}.allocation_pct", spec.get("allocation_pct")),
        )
    if len(horizons) == 3:
        total = sum(h.allocation_pct for h in horizons.values())
        if abs(total - 100) > 0.01:
            p.append(f"horizon allocation_pct must add up to 100 (got {total:g})")
        ordered = [horizons[n] for n in HORIZONS]
        for a, b in zip(ordered, ordered[1:]):
            if a.max_days >= b.min_days:
                p.append(f"horizons {a.name} and {b.name} overlap")
        for h in ordered:
            if h.min_days > h.max_days:
                p.append(f"horizons.{h.name}: min_days is above max_days")

    profile = Profile(
        experience_level=_choice(p, "experience_level", ip.get("experience_level"), {"beginner", "intermediate", "advanced"}),
        account_types=_list(p, "account_types", ip.get("account_types")),
        primary_goal=_choice(p, "primary_goal", ip.get("primary_goal"), {"growth", "income", "preservation", "speculation"}),
        risk_score=risk_score,
        max_portfolio_drawdown_pct=_pct(p, "max_portfolio_drawdown_pct", rt.get("max_portfolio_drawdown_pct")),
        max_position_pct=_pct(p, "max_position_pct", rt.get("max_position_pct")),
        max_sector_pct=_pct(p, "max_sector_pct", rt.get("max_sector_pct")),
        options_allowed=options_allowed,
        margin_allowed=_bool(p, "margin_allowed", rt.get("margin_allowed")),
        min_confidence_to_show=_pct(p, "min_confidence_to_show", rt.get("min_confidence_to_show"), 0, 1),
        preferred_sectors=_list(p, "preferred_sectors", ii.get("preferred_sectors")),
        themes=_list(p, "themes", ii.get("themes")),
        excluded_sectors=_list(p, "excluded_sectors", ii.get("excluded_sectors")),
        excluded_tickers=[t.upper() for t in _list(p, "excluded_tickers", ii.get("excluded_tickers"))],
        emergency_cash_pct=_pct(p, "emergency_cash_pct", wt.get("emergency_cash_pct")),
        withdrawals=withdrawals,
        cash_buffer_pct=_pct(p, "cash_buffer_pct", hp.get("cash_buffer_pct")),
        hedge_trigger_drawdown_pct=_pct(p, "hedge_trigger_drawdown_pct", hp.get("hedge_trigger_drawdown_pct")),
        max_hedge_pct=_pct(p, "max_hedge_pct", hp.get("max_hedge_pct")),
        allowed_hedges=hedges,
        target_annual_return_pct=_pct(p, "target_annual_return_pct", ro.get("target_annual_return_pct"), -100, 1000),
        benchmark=str(ro.get("benchmark", "SPY")).upper(),
        priority=_choice(p, "priority", ro.get("priority"), {"capital_preservation", "balanced", "max_growth"}),
        horizons=horizons,
        stop_loss_pct=_pct(p, "stop_loss_pct", rt.get("stop_loss_pct", 20), 0.5, 50),
        options_use=_choice(p, "options_use", rt.get("options_use", "hedging"), {"hedging", "short_term"}),
        max_option_premium_pct=_pct(p, "max_option_premium_pct", rt.get("max_option_premium_pct", 2), 0, 25),
        min_confidence_to_trade=_pct(p, "min_confidence_to_trade", rt.get("min_confidence_to_trade", 0.70), 0.5, 0.95),
    )
    if profile.max_position_pct > profile.max_sector_pct:
        p.append("max_position_pct cannot be above max_sector_pct")
    if profile.emergency_cash_pct + profile.cash_buffer_pct > 100:
        p.append("emergency_cash_pct + cash_buffer_pct is above 100")
    if p:
        raise ContextError(p)
    return profile
