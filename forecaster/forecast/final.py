"""Layer 4: real forecasts from the three trained layers.

Closed until the user opens it (`cli train open`). After that each run takes the stocks the trained
model is surest about this morning, puts them through Layer 2's evidence loop and Layer 3's sizing,
entry, target and stop, and keeps only calls where the trained model points the same way.
Short = bought calls and puts, medium and long = stocks. Training goes on underneath it.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from ..training import DIR, daily, scoreboard
from . import engine

LENGTH = {"short": "1w", "medium": "1m", "long": "3m"}
PER_HORIZON = 10


def opened(folder: Path = DIR) -> str | None:
    f = folder / "layer4.json"
    return json.loads(f.read_text())["opened"] if f.exists() else None


def open_gate(today: date, folder: Path = DIR) -> dict[str, list[str]]:
    """Only on the user's word. Returns what each length still misses, so the choice is an informed one."""
    missing = scoreboard.ready(scoreboard.by_length(daily.results(folder)))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "layer4.json").write_text(json.dumps({"opened": today.isoformat(), "missing_then": missing}))
    return missing


def close_gate(folder: Path = DIR) -> None:
    (folder / "layer4.json").unlink(missing_ok=True)


def shortlist(day: dict) -> dict[str, dict[str, dict]]:
    """Per horizon, the stocks the trained model is surest about. Stocks are only ever bought, so
    medium and long take 'up' calls; short takes both, as calls and puts."""
    out = {}
    for h, k in LENGTH.items():
        rows = [r for r in day["rows"] if h == "short" or r["f"][k]["call"] == "up"]
        rows.sort(key=lambda r: -r["f"][k]["confidence"])
        out[h] = {r["symbol"]: r["f"][k] for r in rows[:PER_HORIZON]}
    return out


def run(profile, params: dict, options_result: dict | None, states: list, held, today: date | None = None,
        quotes: dict | None = None, folder: Path = DIR, stock=engine.stock_call, option=engine.option_calls,
        log=lambda *_: None) -> dict:
    today = today or date.today()
    if not opened(folder):
        raise ValueError("Layer 4 is closed: it opens when the user says the training is good enough")
    day = next((d for d in daily.locked_days(folder) if d["date"] == today.isoformat()), None)
    if day is None:
        raise ValueError("No locked forecasts for today: Layer 4 works from this morning's run")
    picks = shortlist(day)
    record = scoreboard.by_length(daily.results(folder))

    def note(h, f):
        s = record.get(LENGTH[h])
        return (f"trained model: {f['confidence']:.0%} {f['call']} over {LENGTH[h]}"
                + (f"; its confident calls have been right {s['top_right']:.0%} of the time over {s['days']} live days" if s else ""))

    def call(symbol, horizon, *args):
        f = picks[horizon].get(symbol)
        if not f:
            return {"symbol": symbol, "horizon": horizon, "instrument": "stock", "direction": "up", "status": "pass",
                    "note": "not among the trained model's surest calls"}
        c = stock(symbol, horizon, *args)
        return {**c, "note": f"{c['note']} ({note(horizon, f)})", "trained": f}

    def options_for(symbols, *args, **kw):
        out = []
        for c in option([s for s in symbols if s in picks["short"]], *args, **kw):
            f = picks["short"][c["symbol"]]
            if f["call"] == c["direction"]:
                out.append({**c, "note": f"{c['note']} ({note('short', f)})", "trained": f})
        return out

    names = list(dict.fromkeys(s for h in picks.values() for s in h))
    r = engine.run(profile, params, options_result, states, held, names, quotes=quotes, today=today, call=call,
                   option=options_for, log=log)
    r["layer"], r["model_version"] = 4, day["model_version"]
    return r
