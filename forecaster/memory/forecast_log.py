"""Append-only forecast log: the memory the feedback loop learns from.

Every change is an event appended as one JSON line, so history is never rewritten:

  forecast_created  a new forecast with its reasons and raw/shown confidence
  checkpoint        a price check while the forecast is open (the monitoring step)
  reason_check      whether one stated reason is actually playing out in the market
  resolved          the final price at the target date, which settles the outcome

state() replays the events into one ForecastState per forecast.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

DIRECTIONS = {"up", "down", "flat"}
REASON_CATEGORIES = {"technical", "fundamental", "news", "smart_money", "macro"}
EFFECTS = {"bullish", "bearish", "neutral"}
VERDICTS = {"confirmed", "contradicted", "unclear"}

# How often an open forecast is re-checked, by horizon.
CHECK_EVERY_DAYS = {"short": 1, "medium": 7, "long": 30}
# A "flat" call is right when the move stays inside this band (percent).
FLAT_BAND_PCT = {"short": 1.0, "medium": 3.0, "long": 5.0}


@dataclass
class Reason:
    category: str                 # technical | fundamental | news | smart_money | macro
    claim: str                    # e.g. "RSI 28: oversold, likely bounce"
    expected_effect: str          # bullish | bearish | neutral
    weight: float = 1.0           # share of the forecast this reason carried
    source: str = ""              # tool or article it came from
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class Forecast:
    ticker: str
    horizon: str                  # short | medium | long
    created_on: date
    target_date: date
    price_at_forecast: float
    direction: str                # up | down | flat
    move_low_pct: float           # expected move range, percent
    move_high_pct: float
    raw_confidence: float         # model output before calibration
    confidence: float             # calibrated value shown to the user
    reasons: list[Reason]
    sector: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


@dataclass
class Checkpoint:
    on: date
    price: float
    return_pct: float
    note: str = ""


@dataclass
class ReasonCheck:
    reason_id: str
    on: date
    verdict: str                  # confirmed | contradicted | unclear
    evidence: str


@dataclass
class ForecastState:
    forecast: Forecast
    checkpoints: list[Checkpoint] = field(default_factory=list)
    reason_checks: list[ReasonCheck] = field(default_factory=list)
    resolved_on: date | None = None
    final_price: float | None = None
    realized_return_pct: float | None = None
    direction_hit: bool | None = None
    in_range: bool | None = None

    @property
    def is_open(self) -> bool:
        return self.resolved_on is None

    def latest_verdicts(self) -> dict[str, ReasonCheck]:
        """The most recent check for each reason."""
        out: dict[str, ReasonCheck] = {}
        for rc in sorted(self.reason_checks, key=lambda r: r.on):
            out[rc.reason_id] = rc
        return out

    @property
    def outcome(self) -> str | None:
        """Was the call right, and was it right for the reasons it gave?"""
        if self.is_open:
            return None
        verdicts = self.latest_verdicts()
        weights = {r.id: r.weight for r in self.forecast.reasons}
        confirmed = sum(weights.get(k, 0) for k, v in verdicts.items() if v.verdict == "confirmed")
        contradicted = sum(weights.get(k, 0) for k, v in verdicts.items() if v.verdict == "contradicted")
        if confirmed == contradicted == 0:
            return "unexplained_hit" if self.direction_hit else "unexplained_miss"
        reasons_held = confirmed >= contradicted
        if self.direction_hit:
            return "right_for_right_reasons" if reasons_held else "right_for_wrong_reasons"
        return "wrong_despite_right_reasons" if reasons_held else "wrong_for_wrong_reasons"


def pct_change(start: float, end: float) -> float:
    return (end - start) / start * 100.0


def direction_hit(direction: str, horizon: str, ret_pct: float) -> bool:
    band = FLAT_BAND_PCT[horizon]
    if direction == "flat":
        return abs(ret_pct) <= band
    return ret_pct > 0 if direction == "up" else ret_pct < 0


def _jsonable(obj):
    if isinstance(obj, date):
        return obj.isoformat()
    raise TypeError(type(obj))


def _d(s: str) -> date:
    return date.fromisoformat(s)


class ForecastLog:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    # ---- writing -------------------------------------------------------
    def _append(self, event: str, payload: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"event": event, **payload}, default=_jsonable) + "\n")

    def add_forecast(self, fc: Forecast) -> str:
        problems = []
        if fc.direction not in DIRECTIONS:
            problems.append(f"direction {fc.direction!r}")
        if fc.horizon not in CHECK_EVERY_DAYS:
            problems.append(f"horizon {fc.horizon!r}")
        if not 0 <= fc.raw_confidence <= 1 or not 0 <= fc.confidence <= 1:
            problems.append("confidence must be 0..1")
        if fc.move_low_pct > fc.move_high_pct:
            problems.append("move_low_pct is above move_high_pct")
        if fc.target_date <= fc.created_on:
            problems.append("target_date must be after created_on")
        if not fc.reasons:
            problems.append("a forecast needs at least one reason")
        for r in fc.reasons:
            if r.category not in REASON_CATEGORIES:
                problems.append(f"reason category {r.category!r}")
            if r.expected_effect not in EFFECTS:
                problems.append(f"reason effect {r.expected_effect!r}")
        if fc.id in self.state():
            problems.append(f"duplicate forecast id {fc.id}")
        if problems:
            raise ValueError("Invalid forecast: " + "; ".join(problems))
        fc.ticker = fc.ticker.upper()
        self._append("forecast_created", asdict(fc))
        return fc.id

    def _require_open(self, forecast_id: str) -> ForecastState:
        st = self.state().get(forecast_id)
        if st is None:
            raise KeyError(f"unknown forecast {forecast_id}")
        if not st.is_open:
            raise ValueError(f"forecast {forecast_id} is already resolved")
        return st

    def add_checkpoint(self, forecast_id: str, on: date, price: float, note: str = "") -> Checkpoint:
        st = self._require_open(forecast_id)
        cp = Checkpoint(on, price, pct_change(st.forecast.price_at_forecast, price), note)
        self._append("checkpoint", {"forecast_id": forecast_id, **asdict(cp)})
        return cp

    def check_reason(self, forecast_id: str, reason_id: str, on: date, verdict: str, evidence: str) -> None:
        st = self.state().get(forecast_id)
        if st is None:
            raise KeyError(f"unknown forecast {forecast_id}")
        if reason_id not in {r.id for r in st.forecast.reasons}:
            raise KeyError(f"forecast {forecast_id} has no reason {reason_id}")
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(VERDICTS)}")
        self._append("reason_check", {"forecast_id": forecast_id, "reason_id": reason_id,
                                      "on": on, "verdict": verdict, "evidence": evidence})

    def resolve(self, forecast_id: str, on: date, price: float) -> ForecastState:
        self._require_open(forecast_id)
        self._append("resolved", {"forecast_id": forecast_id, "on": on, "price": price})
        return self.state()[forecast_id]

    # ---- reading -------------------------------------------------------
    def events(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def state(self) -> dict[str, ForecastState]:
        states: dict[str, ForecastState] = {}
        for ev in self.events():
            kind = ev.pop("event")
            if kind == "forecast_created":
                reasons = [Reason(**r) for r in ev.pop("reasons")]
                fc = Forecast(**{**ev, "reasons": reasons,
                                 "created_on": _d(ev["created_on"]), "target_date": _d(ev["target_date"])})
                states[fc.id] = ForecastState(fc)
                continue
            st = states.get(ev["forecast_id"])
            if st is None:
                continue
            if kind == "checkpoint":
                st.checkpoints.append(Checkpoint(_d(ev["on"]), ev["price"], ev["return_pct"], ev.get("note", "")))
            elif kind == "reason_check":
                st.reason_checks.append(ReasonCheck(ev["reason_id"], _d(ev["on"]), ev["verdict"], ev["evidence"]))
            elif kind == "resolved":
                fc = st.forecast
                st.resolved_on, st.final_price = _d(ev["on"]), ev["price"]
                st.realized_return_pct = pct_change(fc.price_at_forecast, ev["price"])
                st.direction_hit = direction_hit(fc.direction, fc.horizon, st.realized_return_pct)
                st.in_range = fc.move_low_pct <= st.realized_return_pct <= fc.move_high_pct
        return states

    def open_forecasts(self) -> list[ForecastState]:
        return [s for s in self.state().values() if s.is_open]

    def resolved_forecasts(self) -> list[ForecastState]:
        return [s for s in self.state().values() if not s.is_open]

    def due_for_checkpoint(self, today: date) -> list[ForecastState]:
        """Open forecasts whose last check is older than their horizon's cadence."""
        due = []
        for s in self.open_forecasts():
            last = max([c.on for c in s.checkpoints], default=s.forecast.created_on)
            if today - last >= timedelta(days=CHECK_EVERY_DAYS[s.forecast.horizon]):
                due.append(s)
        return due

    def due_for_resolution(self, today: date) -> list[ForecastState]:
        return [s for s in self.open_forecasts() if today >= s.forecast.target_date]
