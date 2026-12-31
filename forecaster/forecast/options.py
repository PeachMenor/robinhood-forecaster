"""Bought calls and puts for short-term ideas: pricing, contract choice and the plan.

Only buying is supported. The most a bought option can lose is its premium, so the premium is
the risk, and it is capped by the profile. Prices use Black-Scholes, which is close enough for
planning; the real quote from Robinhood always replaces the estimate before a plan is shown.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

HOLD_BARS = 10                 # trading days a short option idea is held
MIN_DAYS, IDEAL_DAYS = 28, 35  # calendar days to expiry at entry: time decay is slower further out
RATE = 0.04
SPREAD_PCT = 4.0               # assumed cost of buying at the ask and selling at the bid, % of premium
MAX_SPREAD_PCT = 10.0          # a wider quoted spread than this is too expensive to trade
IV_MARKUP = 1.10               # options usually price in a bit more movement than has just happened


def _n(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def price(kind: str, spot: float, strike: float, days: float, iv: float, rate: float = RATE) -> float:
    if kind not in ("call", "put"):
        raise ValueError("kind must be call or put")
    sign = 1 if kind == "call" else -1
    if days <= 0 or iv <= 0:
        return max(0.0, sign * (spot - strike))
    t = days / 365
    sd = iv * math.sqrt(t)
    d1 = (math.log(spot / strike) + (rate + iv * iv / 2) * t) / sd
    return sign * (spot * _n(sign * d1) - strike * math.exp(-rate * t) * _n(sign * (d1 - sd)))


def implied_vol(kind: str, premium: float, spot: float, strike: float, days: float) -> float | None:
    lo, hi = 0.01, 5.0
    if not price(kind, spot, strike, days, lo) <= premium <= price(kind, spot, strike, days, hi):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if price(kind, spot, strike, days, mid) < premium else (lo, mid)
    return round((lo + hi) / 2, 4)


def pick_expiry(expiries: list[date], today: date) -> date | None:
    ok = [e for e in expiries if (e - today).days >= MIN_DAYS]
    return min(ok, key=lambda e: (abs((e - today).days - IDEAL_DAYS), e), default=None)


def plan(kind: str, spot: float, target: float, stop: float, strike: float, expiry: date, today: date,
         iv: float | None = None, bid: float | None = None, ask: float | None = None) -> dict:
    """What one contract costs and what it is worth at the target, at the stop and if nothing moves.
    With a quote the ask is the price paid; without one the price is an estimate and is marked so."""
    days = (expiry - today).days
    quoted = bool(ask and bid is not None and ask > 0)
    if quoted:
        premium = ask
        iv = implied_vol(kind, (bid + ask) / 2, spot, strike, days) or iv
        spread = (ask - bid) / ((ask + bid) / 2) * 100
    else:
        if not iv:
            raise ValueError("an option plan needs a quote or a volatility")
        premium, spread = price(kind, spot, strike, days, iv) * (1 + SPREAD_PCT / 200), None
    iv = iv or 0.4
    hold = HOLD_BARS * 7 / 5
    cut = 1 - (spread if spread is not None else SPREAD_PCT) / 200

    def ret(s: float, after: float) -> float:
        return round((price(kind, s, strike, days - after, iv) * cut / premium - 1) * 100, 1)
    gain, loss, flat = ret(target, hold / 2), ret(stop, hold / 2), ret(spot, hold)
    problems = []
    if days < MIN_DAYS:
        problems.append(f"expires in {days} days; time decay is too fast under {MIN_DAYS}")
    if spread is not None and spread > MAX_SPREAD_PCT:
        problems.append(f"the bid-ask spread is {spread:.0f}% of the price")
    if gain <= 0:
        problems.append("the option would not pay even at the target")
    return {"kind": kind, "strike": strike, "expiry": expiry.isoformat(), "days_to_expiry": days,
            "premium": round(premium, 2), "cost_per_contract_usd": round(premium * 100, 2), "quoted": quoted,
            "iv": round(iv, 4), "spread_pct": round(spread, 1) if spread is not None else None,
            "breakeven_at_expiry": round(strike + premium if kind == "call" else strike - premium, 2),
            "return_at_target_pct": gain, "return_at_stop_pct": loss, "return_if_flat_pct": flat,
            "max_loss_pct": -100.0, "problems": problems}


def value_at(option: dict, spot: float, on: date) -> float:
    """Estimated price of a held option, used when no quote was recorded at the exit."""
    days = (date.fromisoformat(option["expiry"]) - on).days
    return price(option["kind"], spot, option["strike"], days, option["iv"])


def estimate_expiry(today: date) -> date:
    """The third-Friday-style expiry to plan with before a real chain is looked up."""
    d = today + timedelta(days=IDEAL_DAYS)
    return d + timedelta(days=(4 - d.weekday()) % 7)
