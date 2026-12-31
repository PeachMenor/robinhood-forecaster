"""The feedback loop: learn from resolved forecasts.

1. Calibration   - when the agent said 70%, was it right about 70% of the time?
                   Calibrator turns a raw confidence into an honest one, per horizon.
2. Reason audit  - for each kind of reason (technical, news, ...), how often did it
                   actually play out, and did it play out when the call was right?
                   category_weights() tells Layer 3 how much to trust each kind.
3. Trade results - with entry, target and stop on every call: win rate, average win and
                   loss, expectancy per trade and whether the record is net positive.
4. Summary       - a markdown write-up appended to lessons.md.

With little history, every estimate is pulled toward a neutral prior so a handful of
lucky or unlucky calls do not swing the numbers.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .forecast_log import ForecastState

BUCKETS = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0001)]
PRIOR_STRENGTH = 10          # pseudo-forecasts the prior is worth
MIN_CONF, MAX_CONF = 0.05, 0.95


def _bucket(conf: float) -> tuple[float, float]:
    for lo, hi in BUCKETS:
        if lo <= conf < hi:
            return lo, hi
    return BUCKETS[-1]


@dataclass
class BucketStats:
    lo: float
    hi: float
    n: int
    hits: int
    mean_raw: float

    @property
    def hit_rate(self) -> float:
        return self.hits / self.n if self.n else 0.0


def brier_score(states: list[ForecastState], use: str = "confidence") -> float | None:
    """Mean squared gap between confidence and outcome. 0 is perfect, 0.25 is a coin flip at 50%."""
    done = [s for s in states if not s.is_open]
    if not done:
        return None
    return sum((getattr(s.forecast, use) - float(s.direction_hit)) ** 2 for s in done) / len(done)


def calibration_table(states: list[ForecastState]) -> list[BucketStats]:
    groups: dict[tuple, list[ForecastState]] = defaultdict(list)
    for s in states:
        if not s.is_open:
            groups[_bucket(s.forecast.raw_confidence)].append(s)
    out = []
    for lo, hi in BUCKETS:
        g = groups.get((lo, hi), [])
        if g:
            out.append(BucketStats(lo, min(hi, 1.0), len(g), sum(s.direction_hit for s in g),
                                   sum(s.forecast.raw_confidence for s in g) / len(g)))
    return out


class Calibrator:
    """Maps raw confidence to calibrated confidence, separately for each horizon."""

    def __init__(self, prior_strength: float = PRIOR_STRENGTH):
        self.k = prior_strength
        self.tables: dict[str, dict[tuple, BucketStats]] = {}

    def fit(self, states: list[ForecastState]) -> "Calibrator":
        by_h: dict[str, list[ForecastState]] = defaultdict(list)
        for s in states:
            if not s.is_open:
                by_h[s.forecast.horizon].append(s)
        self.tables = {h: {(b.lo, b.hi if b.hi < 1 else 1.0001): b for b in calibration_table(g)}
                       for h, g in by_h.items()}
        return self

    def adjust(self, raw: float, horizon: str) -> float:
        b = self.tables.get(horizon, {}).get(_bucket(raw))
        if b is None:
            calibrated = raw
        else:
            # Shift raw by the bucket's observed error, shrunk toward zero when n is small.
            error = b.hit_rate - b.mean_raw
            calibrated = raw + error * b.n / (b.n + self.k)
        return round(min(MAX_CONF, max(MIN_CONF, calibrated)), 4)


@dataclass
class CategoryStats:
    category: str
    checked: int = 0
    confirmed: int = 0
    contradicted: int = 0
    confirmed_and_hit: int = 0
    confirmed_and_resolved: int = 0

    @property
    def confirm_rate(self) -> float:
        decided = self.confirmed + self.contradicted
        return self.confirmed / decided if decided else 0.5

    @property
    def hit_rate_when_confirmed(self) -> float:
        n = self.confirmed_and_resolved
        return self.confirmed_and_hit / n if n else 0.5


def reason_reliability(states: list[ForecastState]) -> dict[str, CategoryStats]:
    """Per reason category: how often its reasons played out, and whether that led to a right call."""
    stats: dict[str, CategoryStats] = {}
    for s in states:
        cats = {r.id: r.category for r in s.forecast.reasons}
        for reason_id, rc in s.latest_verdicts().items():
            cat = cats.get(reason_id)
            if cat is None:
                continue
            cs = stats.setdefault(cat, CategoryStats(cat))
            cs.checked += 1
            if rc.verdict == "confirmed":
                cs.confirmed += 1
                if not s.is_open:
                    cs.confirmed_and_resolved += 1
                    cs.confirmed_and_hit += int(bool(s.direction_hit))
            elif rc.verdict == "contradicted":
                cs.contradicted += 1
    return stats


def category_weights(states: list[ForecastState], prior_strength: float = PRIOR_STRENGTH) -> dict[str, float]:
    """Multiplier per reason category for Layer 3 (1.0 = neutral, range 0.5..1.5).

    Combines how often the category's reasons played out with how often a confirmed
    reason of that kind came with a right call, both shrunk toward 50%.
    """
    out = {}
    for cat, cs in reason_reliability(states).items():
        decided = cs.confirmed + cs.contradicted
        confirm = (cs.confirmed + 0.5 * prior_strength) / (decided + prior_strength)
        hit = (cs.confirmed_and_hit + 0.5 * prior_strength) / (cs.confirmed_and_resolved + prior_strength)
        score = (confirm + hit) / 2              # 0..1, 0.5 neutral
        out[cat] = round(0.5 + score, 3)         # 0.5..1.5
    return out


def outcome_counts(states: list[ForecastState]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for s in states:
        if s.outcome:
            counts[s.outcome] += 1
    return dict(counts)


@dataclass
class TradeStats:
    trades: int
    wins: int
    hit_target: int
    hit_stop: int
    expired: int
    avg_win_pct: float
    avg_loss_pct: float           # positive number
    total_return_pct: float       # sum of per-trade returns, equal size per trade
    compounded_return_pct: float  # if each trade used the whole stake in turn

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades if self.trades else 0.0

    @property
    def expectancy_pct(self) -> float:
        """Average return per trade, percent of the amount put in."""
        return self.total_return_pct / self.trades if self.trades else 0.0

    @property
    def breakeven_win_rate(self) -> float | None:
        """Win rate needed to break even at the average win and loss seen so far."""
        if not self.avg_win_pct and not self.avg_loss_pct:
            return None
        return self.avg_loss_pct / (self.avg_win_pct + self.avg_loss_pct)

    @property
    def profit_factor(self) -> float | None:
        losses = self.avg_loss_pct * (self.trades - self.wins)
        return (self.avg_win_pct * self.wins) / losses if losses else None

    @property
    def net_positive(self) -> bool:
        return self.total_return_pct > 0


def portfolio_drawdown(states: list[ForecastState]) -> float:
    """How far the closed calls, at the sizes given, sit below their best point (percent of portfolio)."""
    total = best = 0.0
    for s in sorted((s for s in states if not s.is_open and s.forecast.mode == "trade"
                     and s.trade_return_pct is not None), key=lambda s: s.resolved_on):
        total += s.forecast.size_pct * s.trade_return_pct / 100
        best = max(best, total)
    return best - total


def trade_stats(states: list[ForecastState], mode: str | None = "trade") -> TradeStats | None:
    """Results of closed up/down calls that carried entry, target and stop prices. Paper calls
    are counted apart: no money was behind them. mode=None counts both."""
    rets = [(s.exit_reason, s.trade_return_pct) for s in states
            if not s.is_open and s.trade_return_pct is not None and mode in (None, s.forecast.mode)]
    if not rets:
        return None
    wins = [r for _, r in rets if r > 0]
    losses = [-r for _, r in rets if r <= 0]
    growth = 1.0
    for _, r in rets:
        growth *= 1 + r / 100.0
    reasons = [e for e, _ in rets]
    return TradeStats(
        trades=len(rets), wins=len(wins),
        hit_target=reasons.count("hit_target"), hit_stop=reasons.count("hit_stop"),
        expired=reasons.count("expired"),
        avg_win_pct=sum(wins) / len(wins) if wins else 0.0,
        avg_loss_pct=sum(losses) / len(losses) if losses else 0.0,
        total_return_pct=sum(r for _, r in rets),
        compounded_return_pct=(growth - 1) * 100.0,
    )


def summary_markdown(states: list[ForecastState], today: date | None = None) -> str:
    today = today or date.today()
    done = [s for s in states if not s.is_open]
    lines = [f"## Feedback review {today.isoformat()}", ""]
    if not done:
        lines.append("No resolved forecasts yet.")
        return "\n".join(lines) + "\n"
    hits = sum(s.direction_hit for s in done)
    lines.append(f"- Resolved: {len(done)}, direction right: {hits} ({hits / len(done):.0%})")
    lines.append(f"- In expected range: {sum(bool(s.in_range) for s in done)}")
    bs, bs_raw = brier_score(done), brier_score(done, "raw_confidence")
    lines.append(f"- Brier score shown / raw: {bs:.3f} / {bs_raw:.3f} (lower is better)")
    lines += ["", "| Horizon | Confidence | Forecasts | Right |", "|---|---|---|---|"]
    by_h: dict[str, list] = defaultdict(list)
    for s in done:
        by_h[s.forecast.horizon].append(s)
    for h in ("short", "medium", "long"):
        for b in calibration_table(by_h.get(h, [])):
            lines.append(f"| {h} | {b.lo:.0%}-{b.hi:.0%} | {b.n} | {b.hit_rate:.0%} |")
    lines += ["", "| Reason type | Played out | Right call when it did | Weight |", "|---|---|---|---|"]
    weights = category_weights(states)
    for cat, cs in sorted(reason_reliability(states).items()):
        lines.append(f"| {cat} | {cs.confirm_rate:.0%} of {cs.confirmed + cs.contradicted} | "
                     f"{cs.hit_rate_when_confirmed:.0%} | {weights[cat]:.2f} |")
    ts = trade_stats(done)
    if ts:
        be = f"{ts.breakeven_win_rate:.0%}" if ts.breakeven_win_rate is not None else "n/a"
        lines += ["", "| Trades | Target hit | Stop hit | Expired | Win rate | Break-even win rate | "
                      "Avg win | Avg loss | Expectancy per trade | Net |",
                  "|---|---|---|---|---|---|---|---|---|---|",
                  f"| {ts.trades} | {ts.hit_target} | {ts.hit_stop} | {ts.expired} | {ts.win_rate:.0%} | {be} | "
                  f"{ts.avg_win_pct:+.1f}% | -{ts.avg_loss_pct:.1f}% | {ts.expectancy_pct:+.2f}% | "
                  f"{'positive' if ts.net_positive else 'negative'} |"]
    paper = trade_stats(done, "paper")
    if paper:
        lines += ["", f"Paper calls (no money): {paper.trades} closed, {paper.win_rate:.0%} won, "
                      f"{paper.expectancy_pct:+.1f}% each on average."]
    lines += ["", "Outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(outcome_counts(done).items()))]
    lucky = [s for s in done if s.outcome == "right_for_wrong_reasons"]
    if lucky:
        lines.append("Right for the wrong reasons (do not count as skill): "
                     + ", ".join(f"{s.forecast.ticker} {s.forecast.created_on}" for s in lucky))
    return "\n".join(lines) + "\n"
