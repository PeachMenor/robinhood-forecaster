"""US trading days. Holidays as published for 2026-2028; extend CLOSED before the end of 2028."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
CLOSED = {date.fromisoformat(d) for d in """
2026-12-25 2027-01-01 2027-01-18 2027-02-15 2027-03-26 2027-05-31 2027-06-18 2027-07-05 2027-09-06 2027-11-25
2027-12-24 2028-01-17 2028-02-21 2028-04-14 2028-05-29 2028-06-19 2028-07-04 2028-09-04 2028-11-23 2028-12-25
""".split()}
KNOWN_UNTIL = date(2028, 12, 31)
OPEN, CLOSE = time(9, 30), time(16, 0)


def is_trading_day(d: date) -> bool:
    if d > KNOWN_UNTIL:
        raise ValueError("The holiday list in training/days.py ends in 2028: extend it")
    return d.weekday() < 5 and d not in CLOSED


def next_trading_day(d: date) -> date:
    d += timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def ends_week(d: date) -> bool:
    return next_trading_day(d).isocalendar()[:2] != d.isocalendar()[:2]


def now_ny() -> datetime:
    return datetime.now(NY)


def before_open(now: datetime) -> bool:
    return now.astimezone(NY).time() < OPEN


def closed_through(now: datetime) -> date:
    """The last day whose closing price is final (15 minutes after the bell)."""
    now = now.astimezone(NY)
    done = now.time() >= time(16, 15)
    return now.date() if done else now.date() - timedelta(days=1)
