"""How the live forecasts are doing, next to guessing "up" every time, and what helped or misled.

Only locked live mornings count. The head start is shown in its own table and never mixed in.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import DIR, LENGTHS, TOP, headstart, model as mdl

GOAL, MIN_DAYS = 0.75, 60
SOURCE_DAYS, CLEAR = 15, 2.0
CAUSES = ("news", "earnings", "market", "sector", "no_clear_reason")


def by_length(rows: pd.DataFrame) -> dict[str, dict]:
    out = {}
    for k in LENGTHS:
        r = rows[rows["length"] == k] if len(rows) else rows
        if len(r):
            table = headstart.score_days(r["day"].to_numpy(), r["p"].to_numpy(), r["ret"].to_numpy(), TOP)
            out[k] = headstart.summary(table, k)
    return out


def ready(stats: dict[str, dict]) -> dict[str, list[str]]:
    """What each length still misses before it meets the bar suggested for opening Layer 4."""
    out = {}
    for k in LENGTHS:
        s, miss = stats.get(k), []
        if not s:
            out[k] = ["no results yet"]
            continue
        if s["days"] < MIN_DAYS:
            miss.append(f"{s['days']} of {MIN_DAYS} days")
        if s["top_right"] < GOAL:
            miss.append(f"{s['top_right']:.0%} right, goal {GOAL:.0%}")
        if s["top_right"] <= s["always_up_right"]:
            miss.append("no better than always guessing up")
        if s["top_money_pct"] <= 0:
            miss.append("loses money after costs")
        out[k] = miss
    return out


def sources(rows: pd.DataFrame) -> list[dict]:
    """For each evidence source: when it leaned up or down, how often the stock then beat (or trailed)
    the other stocks forecast that day. 50% is no help. `t` is counted on separate periods, and nothing
    is said before SOURCE_DAYS days: every source looks brilliant or useless after one."""
    out = []
    if not len(rows):
        return out
    rel = rows["ret"] - rows.groupby(["day", "length"])["ret"].transform("median")
    for k in LENGTHS:
        m = rows["length"] == k
        for name in mdl.EVIDENCE:
            e = pd.to_numeric(rows.loc[m, f"e_{name}"]).fillna(0.0)
            used = e.abs() >= 0.1
            right = pd.Series(np.sign(e[used]) == np.sign(rel[m][used]))
            daily = right.groupby(rows.loc[right.index, "day"]).mean() - 0.5
            blocks = daily.groupby(np.arange(len(daily)) // LENGTHS[k]).mean()
            if len(daily) < SOURCE_DAYS or len(blocks) < 3 or not blocks.std() > 0:
                continue
            t = blocks.mean() / (blocks.std() / np.sqrt(len(blocks)))
            out.append({"length": k, "source": name, "times": int(used.sum()), "right": round(float(right.mean()), 3), "t": round(float(t), 1)})
    return out


def misses(rows: pd.DataFrame, n: int = 5) -> list[dict]:
    """The confident calls that went most wrong; moves under 1% are not worth explaining."""
    if not len(rows):
        return []
    bad = rows[rows["top"] & (np.sign(rows["p"] - 0.5) != np.sign(rows["ret"])) & (rows["ret"].abs() >= 1)]
    bad = bad.assign(size=bad["ret"].abs()).sort_values("size", ascending=False).drop_duplicates("symbol").head(n)
    return [{"date": r.day, "symbol": r.symbol, "length": r.length, "said": "up" if r.p >= .5 else "down",
             "confidence": round(max(r.p, 1 - r.p), 3), "return_pct": round(r.ret, 2)} for r in bad.itertuples()]


def add_why(day: str, symbol: str, length: str, cause: str, text: str, folder: Path = DIR) -> None:
    if cause not in CAUSES:
        raise ValueError(f"cause must be one of {', '.join(CAUSES)}")
    if length not in LENGTHS:
        raise ValueError(f"length must be one of {', '.join(LENGTHS)}")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "why.jsonl").open("a") as f:
        f.write(json.dumps({"date": day, "symbol": symbol.upper(), "length": length, "cause": cause, "why": text}) + "\n")


def whys(folder: Path = DIR) -> list[dict]:
    f = folder / "why.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def table(stats: dict[str, dict]) -> list[str]:
    out = [f"| Length | Days | Separate periods | Most confident tenth right | They said | All right | Always guessing up | "
           "Confident calls, each after costs | Every stock |", "|---|---|---|---|---|---|---|---|---|"]
    for k, s in stats.items():
        out.append(f"| {k} | {s['days']} | {s['separate_periods']} | {s['top_right']:.1%} | {s['top_said']:.1%} | {s['all_right']:.1%} | "
                   f"{s['always_up_right']:.1%} | {s['top_money_pct']:+.2f}% | {s['market_pct']:+.2f}% |")
    return out


def markdown(rows: pd.DataFrame, today: str, replay: dict | None = None, model: dict | None = None) -> str:
    stats = by_length(rows)
    out = [f"# Training scoreboard {today}", "", "## Live mornings", ""]
    out += table(stats) if stats else ["No live forecast has come due yet."]
    out += ["", f"## Still missing before the {GOAL:.0%} goal", ""]
    out += [f"- {k}: {'; '.join(m) or 'meets every part of the bar'}" for k, m in ready(stats).items()]
    src = sorted(sources(rows), key=lambda s: -abs(s["t"]))[:10]
    if src:
        out += ["", "## What helped and what misled", "", "| Length | Source | Times | Pointed the right way | t (under 2 is noise) |", "|---|---|---|---|---|"]
        out += [f"| {s['length']} | {s['source']} | {s['times']} | {s['right']:.0%} | {s['t']} |" for s in src]
    if replay:
        out += ["", f"## Head start: past prices, {replay['judged_on'][0]}-{replay['judged_on'][1]} (does not count toward the goal)", ""]
        out += table(replay["lengths"])
    if model:
        out += ["", f"Model version {model['version']}, in use since {model['adopted']}."]
    return "\n".join(out + ["", "Model forecast, not financial advice.", ""])
