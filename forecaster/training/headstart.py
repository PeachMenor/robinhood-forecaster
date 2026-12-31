"""The head start: replay past years so the model does not begin from zero.

Every past day is treated like a live morning: signals from the closes before it, entry at its
open, scored at the five lengths. Each test year is forecast by a model that saw only earlier
years. The settings and the scale of the confidence come from the first half of the test years;
the second half judges them.

Prices only: old news and old analyst views cannot be replayed. Yahoo has no delisted companies,
so results are a little better than real life. Never mixed with the live scoreboard.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from ..knowledge import pattern_study
from . import COST_PCT, DIR, LENGTHS, TOP, model as mdl

START = "2015-06-01"
STOCKS = 200
RECIPES = [{"years": y, "ridge": r} for y in (3, 20) for r in (0.001, 0.03, 0.3)]
RESULT = DIR / "headstart.json"


def fetch(symbols: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Adjusted daily bars, in batches."""
    import yfinance as yf
    out = {}
    for i in range(0, len(symbols), 50):
        part = symbols[i:i + 50]
        raw = yf.download(part, start=start, auto_adjust=True, group_by="ticker", progress=False, threads=6)
        for s in part:
            if s not in raw.columns.get_level_values(0):
                continue
            df = raw[s][["Open", "High", "Low", "Close", "Volume"]].dropna()
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            if len(df):
                out[s] = df
    return out


def stock_rows(df: pd.DataFrame, spy: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """Features known before each morning's open, with the return at each length from that open."""
    X = mdl.features(df, spy, vix).shift(1)                      # yesterday's close is the last thing known
    for k, n in LENGTHS.items():
        X[f"r_{k}"] = (df["Close"].shift(-(n - 1)) / df["Open"] - 1) * 100
    return X[X[mdl.FEATURES].notna().all(axis=1)].astype("float32")


def _rows(args):
    return stock_rows(*args)


def build(symbols: list[str], start: str = START) -> pd.DataFrame:
    frames = fetch(symbols + ["SPY", "^VIX"], start)
    spy, vix = frames.pop("SPY"), frames.pop("^VIX")["Close"]
    names = [s for s in frames if len(frames[s]) > 300]
    with ProcessPoolExecutor(3) as ex:
        parts = list(ex.map(_rows, [(frames[s], spy, vix) for s in names], chunksize=8))
    out = pd.concat(parts, keys=names, names=["symbol", "date"]).reset_index()
    return out.sort_values("date", kind="stable").reset_index(drop=True)


def sample_stocks(pool: list[dict], n: int = STOCKS, before: str = START) -> list[str]:
    """Members since before the replay starts, balanced by sector."""
    a, b = pattern_study.pick([m for m in pool if m["added"] < before], (n // 2, n - n // 2), seed=11)
    return a + b


# ---- walk forward ----------------------------------------------------------

def train(rows: pd.DataFrame, length: str, recipe: dict, until: pd.Timestamp) -> dict | None:
    """Fit on forecasts whose result was already known before `until`."""
    last = until - pd.offsets.BDay(LENGTHS[length] + 1)
    first = until - pd.DateOffset(years=recipe["years"])
    r = rows[f"r_{length}"]
    t = rows[(rows["date"] < last) & (rows["date"] >= first) & r.notna()]
    if len(t) < 2000:
        return None
    t = t.iloc[::max(1, len(t) // 150_000)]
    return mdl.fit_price(t[mdl.FEATURES].to_numpy(float), (t[f"r_{length}"] > 0).to_numpy(float), recipe["ridge"])


def score_days(day: np.ndarray, p: np.ndarray, ret: np.ndarray, top: int = TOP) -> pd.DataFrame:
    """Per day: how often the calls were right, all of them and the most confident ones, against
    guessing 'up' on every stock that day; and the money, after costs, on the confident ones."""
    d = pd.DataFrame({"day": day, "p": p, "ret": ret})
    d["conf"], up = (d["p"] - 0.5).abs(), d["p"] >= 0.5
    d["right"] = np.where(up, d["ret"] > 0, d["ret"] < 0)
    d["money"] = np.where(up, d["ret"], -d["ret"]) - COST_PCT
    d["rose"] = d["ret"] > 0
    best = d.sort_values("conf", ascending=False, kind="stable").groupby("day").head(top)
    g, b = d.groupby("day"), best.groupby("day")
    return pd.DataFrame({"all": g["right"].mean(), "top": b["right"].mean(), "up": g["rose"].mean(),
                         "said": b["conf"].mean() + 0.5, "money": b["money"].mean(), "market": g["ret"].mean() - COST_PCT, "n": g.size()})


def summary(days: pd.DataFrame, length: str) -> dict:
    """Averages over days. Forecasts made n days apart overlap, so t is counted on n-day blocks."""
    edge = days["top"] - days["up"]
    blocks = edge.groupby(np.arange(len(edge)) // LENGTHS[length]).mean()
    t = float(blocks.mean() / (blocks.std() / np.sqrt(len(blocks)))) if len(blocks) > 2 and blocks.std() > 0 else 0.0
    f = lambda c: round(float(days[c].mean()), 4)
    return {"days": len(days), "separate_periods": len(blocks), "all_right": f("all"), "top_right": f("top"), "top_said": f("said"),
            "always_up_right": f("up"), "top_money_pct": round(f("money"), 3), "market_pct": round(f("market"), 3), "edge_t": round(t, 2)}


def unseen(rows: pd.DataFrame, length: str, recipe: dict, years) -> list[tuple[pd.DataFrame, np.ndarray]]:
    """Each year forecast by a model that saw only the years before it."""
    out = []
    for y in years:
        m = train(rows, length, recipe, pd.Timestamp(y, 1, 1))
        t = rows[(rows["date"].dt.year == y) & rows[f"r_{length}"].notna()]
        if m is None or t.empty:
            continue
        out.append((t, mdl.price_logit(m, t[mdl.FEATURES].to_numpy(float))))
    return out


def scale_of(parts: list, length: str) -> tuple[float, float]:
    z = np.concatenate([z for _, z in parts])
    return mdl.honest(z, np.concatenate([(t[f"r_{length}"] > 0).to_numpy(float) for t, _ in parts]))


def rescale(m: dict, scale: tuple[float, float]) -> dict:
    a, b = scale
    coef = np.asarray(m["coef"]) * b
    coef[0] += a
    return {**m, "coef": coef.tolist(), "scale": round(b, 3)}


def walk(rows: pd.DataFrame, length: str, recipe: dict, years, scale=(0.0, 1.0)) -> pd.DataFrame:
    top = max(1, TOP * rows["symbol"].nunique() // 100)          # the same share of each day as live: 10 in 100
    a, b = scale
    return pd.concat([score_days(t["date"].to_numpy(), mdl.sigmoid(a + b * z), t[f"r_{length}"].to_numpy(float), top)
                      for t, z in unseen(rows, length, recipe, years)])


def fit(rows: pd.DataFrame, length: str, recipe: dict, until: pd.Timestamp, back: int = 6) -> dict | None:
    """A price model ready for use: fitted on all known results, its confidence scaled by the years before."""
    m = train(rows, length, recipe, until)
    known = rows[rows["date"] < until - pd.offsets.BDay(LENGTHS[length] + 1)]
    parts = unseen(known, length, recipe, range(until.year - back, until.year + 1)) if m else []
    return rescale(m, scale_of(parts, length)) if parts else None


def run(rows: pd.DataFrame, choose=range(2019, 2023), judge=range(2023, 2027), today: date | None = None) -> tuple[dict, dict]:
    """Returns the first live model and the replay's results."""
    result, lengths = {}, {}
    for k in LENGTHS:
        tried = [(walk(rows, k, r, choose)["top"].mean(), i) for i, r in enumerate(RECIPES)]
        recipe = RECIPES[max(tried)[1]]
        days = walk(rows, k, recipe, judge, scale_of(unseen(rows, k, recipe, choose), k))
        result[k] = {**summary(days, k), "recipe": recipe,
                     "by_year": {int(y): {"top": round(g["top"].mean(), 3), "up": round(g["up"].mean(), 3)}
                                 for y, g in days.groupby(days.index.year)}}
        lengths[k] = {"price": fit(rows, k, recipe, rows["date"].iloc[-1] + pd.Timedelta(days=1)),
                      "recipe": recipe, "evidence": mdl.start_evidence()}
    day = (today or date.today()).isoformat()
    return ({"version": 1, "adopted": day, "features": mdl.FEATURES, "lengths": lengths},
            {"date": day, "stocks": int(rows["symbol"].nunique()), "judged_on": [min(judge), max(judge)], "lengths": result})


def save_result(result: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1))
