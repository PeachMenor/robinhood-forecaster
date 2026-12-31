"""Weekly learning: results go back into the three layers.

Layer 3  a challenger for each length (price part refitted on fresh prices, then evidence weights
         refitted on live results) replaces the current one only if it does better on live
         forecasts neither of them has seen.
Layer 2  evidence.py scales each source by the weight that survived (model.source_multipliers).
Layer 1  lessons.md gets what worked, what did not, and why the worst calls went wrong.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import DIR, LENGTHS, daily, days, headstart, model as mdl, picker, scoreboard

LESSONS = DIR.parent / "memory" / "lessons.md"
TEST_SHARE = 0.4          # the newest part of the live results is kept for judging
MIN_TRAIN_DAYS = 15
MIN_PERIODS = 5           # separate, non-overlapping periods in the judging part
MIN_T = 2.0               # one lucky stretch does not get a change through


def split(rows: pd.DataFrame, length: str, seen_through: str | None) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Older results to learn from, newer ones to judge on. Results still open when the judging part
    starts are left out of the first, and days that helped adopt the current version out of the second."""
    r, n = rows[rows["length"] == length], LENGTHS[length]
    d = sorted(r["day"].unique())
    cut = int(len(d) * (1 - TEST_SHARE))
    test = [x for x in d[cut:] if not seen_through or x > seen_through]
    if not test:
        return None
    train = [x for x in d if x < test[0]][:-n]
    if len(train) < MIN_TRAIN_DAYS or len(test) < MIN_PERIODS * n:
        return None
    return r[r["day"].isin(train)], r[r["day"].isin(test)]


def arrays(r: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = r[[f"x_{f}" for f in mdl.FEATURES]].to_numpy(float)
    E = r[[f"e_{k}" for k in mdl.EVIDENCE]].apply(pd.to_numeric).fillna(0.0).to_numpy(float)
    return X, E, (r["ret"] > 0).to_numpy(float)


def compare(test: pd.DataFrame, old: dict, new: dict, length: str) -> dict:
    """Is the challenger's probability closer to what happened? Counted on separate periods."""
    X, E, y = arrays(test)
    loss = {}
    for name, m in (("old", old), ("new", new)):
        p = np.clip(mdl.combine(mdl.price_logit(m["price"], X), E, m["evidence"]), .01, .99)
        loss[name] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    gain = pd.Series(loss["old"] - loss["new"]).groupby(test["day"].to_numpy()).mean()
    blocks = gain.groupby(np.arange(len(gain)) // LENGTHS[length]).mean()
    sd = blocks.std()
    t = float(blocks.mean() / (sd / np.sqrt(len(blocks)))) if len(blocks) > 1 and sd > 0 else 0.0
    return {"gain": round(float(gain.mean()), 5), "t": round(t, 2), "days": len(gain), "periods": len(blocks),
            "better": bool(gain.mean() > 0 and t >= MIN_T and len(blocks) >= MIN_PERIODS)}


def improve(rows: pd.DataFrame, model: dict, price_rows=None) -> tuple[dict, list[dict]]:
    """Try both challengers on every length. `price_rows` is called only if some length has enough results."""
    new, notes, prices = copy.deepcopy(model), [], None
    for k, n in LENGTHS.items():
        cur = new["lengths"][k]
        parts = split(rows, k, cur.get("seen_through")) if len(rows) else None
        if parts is None:
            notes.append({"length": k, "change": None, "note": "not enough separate results yet to judge a change"})
            continue
        train, test = parts
        first = pd.Timestamp(test["day"].min())
        changed = False
        for part in ("price", "evidence"):
            trial = copy.deepcopy(cur)
            if part == "price":
                if price_rows is None:
                    continue
                prices = price_rows() if prices is None else prices
                fitted = headstart.fit(prices, k, cur["recipe"], first)
                if fitted is None:
                    continue
                trial["price"] = fitted
            else:
                X, E, y = arrays(train)
                per_day = train.groupby("day").size().mean()
                trial["evidence"] = mdl.fit_evidence(mdl.price_logit(cur["price"], X), E, y, 10 / (per_day * n))
            c = compare(test, cur, trial, k)
            notes.append({"length": k, "change": part, **c})
            if c["better"]:
                cur, changed = trial, True
        if changed:
            cur["seen_through"] = test["day"].max()
            new["lengths"][k] = cur
    return new, notes


def lesson(rows: pd.DataFrame, notes: list[dict], version: tuple[int, int], today: date, why: list[dict]) -> str:
    out = [f"## Training week to {today}", ""]
    stats = scoreboard.by_length(rows)
    out += scoreboard.table(stats) if stats else ["No live forecast has come due yet."]
    src = scoreboard.sources(rows)
    good = [f"{s['source']} at {s['length']} ({s['right']:.0%} of {s['times']})" for s in src if s["t"] >= scoreboard.CLEAR]
    bad = [f"{s['source']} at {s['length']} ({s['right']:.0%} of {s['times']})" for s in src if s["t"] <= -scoreboard.CLEAR]
    out += ["", f"- Pointed the right way: {', '.join(good) or 'nothing clear yet'}",
            f"- Misled: {', '.join(bad) or 'nothing clear yet'}"]
    for m in scoreboard.misses(rows[rows["day"] >= str(today - timedelta(days=100))] if len(rows) else rows):
        w = next((x for x in reversed(why) if (x["date"], x["symbol"], x["length"]) == (m["date"], m["symbol"], m["length"])), None)
        out.append(f"- Confident and wrong: {m['symbol']} {m['length']} from {m['date']}, said {m['said']}, moved {m['return_pct']:+}%"
                   + (f". {w['cause'].replace('_', ' ')}: {w['why']}" if w else ""))
    if why:
        out.append("- Causes of the misses looked into: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in Counter(w["cause"] for w in why).most_common()))
    names = {"price": "price signals", "evidence": "news and evidence weights"}
    for x in notes:
        out.append(f"- {x['length']}: " + (x["note"] if not x["change"] else
                   f"new {names[x['change']]} {'adopted' if x['better'] else 'rejected'} (gain {x['gain']:+}, t {x['t']}, {x['periods']} separate periods)"))
    out.append(f"- Model version {version[0]}" + (f" replaced by {version[1]}" if version[1] != version[0] else " kept"))
    return "\n".join(out) + "\n"


def due(folder: Path = DIR, now: datetime | None = None) -> date | None:
    """The last finished trading week, if it has not been learned from yet."""
    d = days.closed_through(now or days.now_ny())
    while not (days.is_trading_day(d) and days.ends_week(d)):
        d -= timedelta(days=1)
    f = folder / "learned.json"
    last = json.loads(f.read_text())["week"] if f.exists() else ""
    return d if d.isoformat() > last else None


def fresh_prices() -> pd.DataFrame:
    return headstart.build(headstart.sample_stocks(picker.sp500(date.today())))


def weekly(folder: Path = DIR, now: datetime | None = None, lessons: Path = LESSONS, price_rows=fresh_prices,
           log=print) -> dict | None:
    week, model = due(folder, now), mdl.load(folder / "model.json")
    rows = daily.results(folder)
    if week is None or model is None or rows.empty:
        return None
    new, notes = improve(rows, model, price_rows)
    if any(n.get("better") for n in notes):
        new.update(version=model["version"] + 1, adopted=week.isoformat())
        mdl.save(new, folder / "model.json")
    text = lesson(rows, notes, (model["version"], new["version"]), week, scoreboard.whys(folder))
    with lessons.open("a") as f:
        f.write("\n" + text)
    (folder / "learned.json").write_text(json.dumps({"week": week.isoformat(), "notes": notes}))
    log(text)
    return {"version": new["version"], "notes": notes}
