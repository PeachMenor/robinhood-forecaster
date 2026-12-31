"""Does a pattern map learned on one year still pay on later years and on other stocks?

  1. lock()      picks 100 mapping stocks and 50 validation stocks (S&P 500 members since before
                 2021, balanced by sector), learns the pattern map from 2021 prices of the 100 only,
                 and saves map, stock lists and rules with a fingerprint. Nothing after 2021 is fetched.
  2. run("map")  trades the locked map on the 100 stocks, 2022 onwards.
  3. run("new")  trades it once on the 50 stocks the map never saw. The verdict comes from here.

A pattern is compared with similar stocks: the other stocks of the group, on the same day, on the
same side of their own 50-day average. Bars overlap and stocks move together, so significance is
counted on time blocks (weeks in 2021, months in the test), never on single trades.

Prices are split-adjusted but not dividend-adjusted. Yahoo drops delisted companies, so results
are a little better than a real trader would have had.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import patterns

HOLDS = (5, 10, 20)          # days a trade is held
SEED = 2021
RULES = {
    "map_year": 2021, "holds": list(HOLDS), "min_seen": 30, "min_weeks": 10, "min_t": 1.0,
    "round_trip_cost_pct": 0.10, "stop_atr": 3.0, "stop_cap_pct": 20.0,
    "pass": {"net_return_above": 0.0, "edge_t_at_least": 2.0, "good_years_at_least": 3, "of_years": 5},
}
DIR = Path(__file__).resolve().parents[2] / "private" / "knowledge" / "patterns"
LOCK = DIR / "map_2021.json"
SOURCE = "https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&action=raw"


# ---- data ------------------------------------------------------------------

def parse_members(text: str) -> list[dict]:
    t = text[text.index("Date added", text.index("wikitable")):]
    t = t[:t.index("\n|}")]
    out = []
    for r in t.split("\n|-"):
        m = re.search(r"\{\{\w*Symbol\|([\w.]+)", r)
        d = re.findall(r"\b(?:19|20)\d\d-\d\d-\d\d\b", r)
        cells = [c.strip() for c in re.split(r"\n\|\|?|\|\|", r[m.end():])] if m else []
        sector = next((c for c in cells if c in SECTORS), None)
        if m and d and sector:
            out.append({"symbol": m[1].replace(".", "-"), "sector": sector, "added": d[0]})
    return out


SECTORS = {"Industrials", "Health Care", "Information Technology", "Utilities", "Financials", "Materials",
           "Consumer Discretionary", "Real Estate", "Communication Services", "Consumer Staples", "Energy"}


def members() -> list[dict]:
    import ssl
    import urllib.request

    import certifi
    req = urllib.request.Request(SOURCE, headers={"User-Agent": "stock-research-script/1.0"})
    ctx = ssl.create_default_context(cafile=certifi.where())
    return parse_members(urllib.request.urlopen(req, context=ctx, timeout=30).read().decode())


def pick(pool: list[dict], sizes=(100, 50), seed: int = SEED) -> tuple[list[str], list[str]]:
    """Random draw, each sector filled in proportion to its share of the pool."""
    rng = random.Random(seed)
    by: dict[str, list[str]] = {}
    for m in sorted(pool, key=lambda m: m["symbol"]):
        by.setdefault(m["sector"], []).append(m["symbol"])
    for v in by.values():
        rng.shuffle(v)
    # Sectors laid end to end: an even step through the line takes each in proportion.
    line = [s for k in sorted(by) for s in by[k]]
    names = [line[int(j * len(line) / sum(sizes))] for j in range(sum(sizes))]
    every = sum(sizes) // sizes[1]
    new = names[every - 1::every][:sizes[1]]
    return [s for s in names if s not in new], new


def fetch(symbols: list[str], start: str, end: str | None) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    raw = yf.download(symbols, start=start, end=end, auto_adjust=False, group_by="ticker", progress=False, threads=8)
    out = {}
    for s in symbols:
        if s not in raw.columns.get_level_values(0):
            continue
        df = raw[s][["Open", "High", "Low", "Close"]].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        if len(df):
            out[s] = df
    return out


# ---- outcomes --------------------------------------------------------------

def outcomes(frames: dict[str, pd.DataFrame], first: str, last: str) -> dict:
    """Trades entered at the open after each bar, for bars inside [first, last]. An outcome that
    would need prices after `last` is dropped, so a 2021 map cannot use 2022."""
    days = sorted(set().union(*(df.index for df in frames.values())))
    idx = pd.DatetimeIndex(days)
    P = {k: pd.DataFrame({s: df[k] for s, df in frames.items()}).reindex(idx) for k in ("Open", "High", "Low", "Close")}
    inside = (idx >= first) & (idx <= last)
    prev = P["Close"].shift(1)
    tr = np.maximum(P["High"] - P["Low"], np.maximum((P["High"] - prev).abs(), (P["Low"] - prev).abs()))
    atr = tr.rolling(14).mean()
    entry = P["Open"].shift(-1)
    risk = np.minimum(RULES["stop_atr"] * atr / P["Close"], RULES["stop_cap_pct"] / 100)
    stop = entry * (1 - risk)
    side = P["Close"] > P["Close"].rolling(50).mean()
    known = P["Close"].rolling(50).mean().notna()
    end = np.searchsorted(idx, pd.Timestamp(last), side="right") - 1
    plain, traded = {}, {}
    for h in HOLDS:
        ok = pd.Series(inside & (np.arange(len(idx)) + h <= end), idx)
        raw = (P["Close"].shift(-h) / entry - 1) * 100
        exit_ = P["Close"].shift(-h)
        for j in range(h, 0, -1):                        # the earliest touch overwrites later ones
            lo, op = P["Low"].shift(-j), P["Open"].shift(-j)
            fill = np.minimum(stop, op) if j > 1 else stop
            exit_ = exit_.where(~(lo <= stop), fill)
        net = (exit_ / entry - 1) * 100 - RULES["round_trip_cost_pct"]
        good = known.mul(ok, axis=0) & raw.notna() & risk.notna()
        plain[h], traded[h] = raw.where(good), net.where(good)
    return {"plain": plain, "net": traded, "side": side}


def peers(frame: pd.DataFrame, side: pd.DataFrame) -> pd.DataFrame:
    """Average of the other stocks on the same day and the same side of their own trend."""
    out = pd.DataFrame(np.nan, frame.index, frame.columns)
    for flag in (True, False):
        m = (side == flag) & frame.notna()
        x = frame.where(m)
        n, tot = m.sum(axis=1), x.sum(axis=1)
        out = out.where(~m, x.rsub(tot, axis=0).div((n - 1).where(n > 5), axis=0))
    return out


def signals(frames: dict[str, pd.DataFrame], index) -> dict[str, pd.DataFrame]:
    per = {s: patterns.detect(df) for s, df in frames.items()}
    return {c: pd.DataFrame({s: d[c] for s, d in per.items()}).reindex(index).eq(True) for c in patterns.columns()}


def _t(x: pd.Series, block: str) -> tuple[float, int]:
    g = x.groupby(x.index.to_period(block)).mean()
    if len(g) < 3 or not g.std():
        return 0.0, len(g)
    return float(g.mean() / (g.std() / np.sqrt(len(g)))), len(g)


def _flat(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    x = frame.where(mask).stack()
    return x.dropna().droplevel(1)


# ---- the map ---------------------------------------------------------------

def learn(frames: dict[str, pd.DataFrame], first: str, last: str) -> list[dict]:
    o = outcomes(frames, first, last)
    sig = signals(frames, o["side"].index)
    rows = []
    for h in HOLDS:
        ex = o["plain"][h] - peers(o["plain"][h], o["side"])
        for c, m in sig.items():
            x = _flat(ex, m)
            if len(x) < 5:
                continue
            t, weeks = _t(x, "W")
            wk = x.groupby(x.index.to_period("W")).mean()
            rows.append({"pattern": c, "hold": h, "seen": len(x), "weeks": weeks, "edge": float(wk.mean()),
                         "se": float(wk.std() / np.sqrt(len(wk))) if len(wk) > 2 else None, "t": t,
                         "worked": float((x > 0).mean())})
    out = []
    for h in HOLDS:                                      # shrink: how much of the spread is not noise?
        r = [x for x in rows if x["hold"] == h and x["se"]]
        prior = max(0.0, float(np.var([x["edge"] for x in r]) - np.mean([x["se"] ** 2 for x in r]))) if r else 0.0
        for x in r:
            x["shrunk"] = x["edge"] * prior / (prior + x["se"] ** 2)
    best: dict[str, dict] = {}
    for x in rows:
        if x["se"] and abs(x["t"]) > abs(best.get(x["pattern"], {"t": -1e-9})["t"]):
            best[x["pattern"]] = x
    for c in patterns.columns():
        x = best.get(c)
        if x is None:
            out.append({"pattern": c, "textbook": patterns.textbook(c), "use": "ignore", "seen": 0})
            continue
        enough = x["seen"] >= RULES["min_seen"] and x["weeks"] >= RULES["min_weeks"] and abs(x["t"]) >= RULES["min_t"]
        out.append({"pattern": c, "textbook": patterns.textbook(c), "hold": x["hold"], "seen": x["seen"],
                    "weeks": x["weeks"], "edge_pct": round(x["edge"], 3), "shrunk_pct": round(x["shrunk"], 3),
                    "t": round(x["t"], 2), "worked": round(x["worked"], 3),
                    "use": ("buy" if x["t"] > 0 else "avoid") if enough else "ignore"})
    return out


# ---- the test --------------------------------------------------------------

def trade(frames: dict[str, pd.DataFrame], pmap: list[dict], first: str, last: str, o=None, sig=None) -> dict:
    """Buy at the next open after each "buy" pattern, one position per stock and pattern at a time."""
    o = o or outcomes(frames, first, last)
    sig = sig or signals(frames, o["side"].index)
    window = pd.Series((o["side"].index >= first) & (o["side"].index <= last), o["side"].index)
    base = {h: peers(o["net"][h], o["side"]) for h in HOLDS}
    plain = {h: o["plain"][h] - peers(o["plain"][h], o["side"]) for h in HOLDS}
    rows, avoid, per = [], [], {}
    for p in pmap:
        if p["use"] == "ignore":
            continue
        h, m = p["hold"], sig[p["pattern"]].mul(window, axis=0)
        if p["use"] == "avoid":
            x = _flat(plain[h], m)
            avoid.append(x)
            per[p["pattern"]] = {"use": "avoid", "seen": len(x), "edge_pct": round(float(x.mean()), 3) if len(x) else None,
                                 "t": round(_t(x, "M")[0], 2) if len(x) else None}
            continue
        got = []
        net, ref = o["net"][h], base[h]
        for s in net.columns:
            hits, free = np.flatnonzero(m[s].to_numpy() & net[s].notna().to_numpy() & ref[s].notna().to_numpy()), -1
            for i in hits:
                if i > free:
                    got.append((net.index[i], s, p["pattern"], h, net[s].iat[i], ref[s].iat[i]))
                    free = i + h
        rows += got
        x = pd.Series([g[4] - g[5] for g in got], [g[0] for g in got], dtype=float)
        per[p["pattern"]] = {"use": "buy", "seen": len(got), "net_pct": round(float(np.mean([g[4] for g in got])), 3) if got else None,
                             "edge_pct": round(float(x.mean()), 3) if got else None, "t": round(_t(x, "M")[0], 2) if got else None}
    r = pd.DataFrame(rows, columns=["day", "symbol", "pattern", "hold", "net", "peers"])
    # Two patterns on the same stock and day are one trade: keep the first of the shorter hold.
    r = r.sort_values(["day", "hold"]).drop_duplicates(["day", "symbol"]).set_index("day")
    return {"summary": summary(r), "patterns": per, "avoid": _avoid(avoid), "trades": r}


def _avoid(parts) -> dict:
    x = pd.concat(parts) if parts else pd.Series(dtype=float)
    return {"seen": len(x), "edge_pct": round(float(x.mean()), 3) if len(x) else None,
            "t": round(_t(x, "M")[0], 2) if len(x) else None}


def summary(r: pd.DataFrame) -> dict:
    if r.empty:
        return {"trades": 0, "passed": False}
    ex = r["net"] - r["peers"]
    t, months = _t(ex, "M")
    years = {str(y): {"trades": len(g), "net_pct": round(float(g["net"].mean()), 3),
                      "edge_pct": round(float((g["net"] - g["peers"]).mean()), 3)} for y, g in r.groupby(r.index.year)}
    good = sum(v["edge_pct"] > 0 and v["net_pct"] > 0 for v in years.values())
    rule = RULES["pass"]
    checks = {"makes_money": bool(r["net"].mean() > rule["net_return_above"]), "beats_peers": bool(t >= rule["edge_t_at_least"]),
              "most_years": bool(good >= rule["good_years_at_least"])}
    return {"trades": len(r), "months": months, "net_pct": round(float(r["net"].mean()), 3),
            "peers_pct": round(float(r["peers"].mean()), 3), "edge_pct": round(float(ex.mean()), 3), "edge_t": round(t, 2),
            "win_rate": round(float((r["net"] > 0).mean()), 3), "peer_note": "same stop and cost, no pattern",
            "years": years, "good_years": good, "checks": checks, "passed": all(checks.values())}


# ---- lock and reveal -------------------------------------------------------

def _sha(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def lock(exclude: set[str] = frozenset()) -> dict:
    if LOCK.exists():
        raise ValueError("Already locked. A locked map is never replaced.")
    y = RULES["map_year"]
    pool = [m for m in members() if m["added"] < f"{y}-01-01" and m["symbol"] not in exclude]
    # A stock needs a full 2021 and the months before it (moving averages). Checked on 2021 data only.
    frames = fetch([m["symbol"] for m in pool], f"{y - 1}-06-01", f"{y + 1}-01-01")
    full = {s for s, df in frames.items() if (df.index >= f"{y}-01-01").sum() >= 250 and len(df) >= 390}
    a, b = pick([m for m in pool if m["symbol"] in full])
    use = {s: frames[s] for s in a}
    if max(df.index[-1] for df in use.values()) > pd.Timestamp(f"{y}-12-31"):
        raise RuntimeError("prices after the map year were fetched")
    sector = {m["symbol"]: m["sector"] for m in pool}
    body = {"made_on": date.today().isoformat(), "source": SOURCE, "seed": SEED, "rules": RULES,
            "pool": len(full), "map_stocks": a, "new_stocks": b, "sectors": {s: sector[s] for s in a + b},
            "map": learn(use, f"{y}-01-01", f"{y}-12-31")}
    DIR.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps({"sha256": _sha(body), **body}, indent=1))
    return load()


def load() -> dict:
    if not LOCK.exists():
        raise ValueError("No locked map: run the lock step before looking at later prices")
    d = json.loads(LOCK.read_text())
    if _sha({k: v for k, v in d.items() if k != "sha256"}) != d["sha256"]:
        raise ValueError("The locked map was changed after it was made")
    return d


def run(group: str, end: str | None = None) -> dict:
    """group: "map" (the 100) or "new" (the 50, judged once)."""
    d = load()
    out = DIR / f"result_{group}.json"
    if group == "new" and out.exists():
        raise ValueError("The new stocks were already used. A second look would no longer be a fair test.")
    y = d["rules"]["map_year"]
    names = d[f"{group}_stocks"]
    frames = fetch(names, f"{y - 1}-06-01", end)
    if len(frames) < 0.95 * len(names):
        raise RuntimeError(f"only {len(frames)} of {len(names)} stocks have prices; not judging on part of the group")
    first, last = f"{y + 1}-01-01", str(max(df.index[-1] for df in frames.values()).date())
    o = outcomes(frames, first, last)
    sig = signals(frames, o["side"].index)
    main = trade(frames, d["map"], first, last, o, sig)
    text = [{"pattern": c, "hold": 10, "use": {1: "buy", -1: "avoid", 0: "ignore"}[patterns.textbook(c)]}
            for c in patterns.columns()]
    book = trade(frames, text, first, last, o, sig)
    res = {"locked_sha256": d["sha256"], "group": group, "stocks": len(frames), "missing": sorted(set(names) - set(frames)),
           "from": first, "to": last, "map": main["summary"], "map_avoid": main["avoid"], "per_pattern": main["patterns"],
           "textbook": book["summary"], "textbook_avoid": book["avoid"], "relearned_yearly": _relearn(d, frames, group, last)}
    out.write_text(json.dumps(res, indent=1))
    main["trades"].reset_index().to_csv(DIR / f"trades_{group}.csv", index=False)
    return res


def _relearn(d: dict, frames: dict, group: str, last: str) -> dict:
    """Side check: learn from every year so far on the 100 stocks, trade the next year."""
    y0 = d["rules"]["map_year"]
    teach = frames if group == "map" else fetch(d["map_stocks"], f"{y0 - 1}-06-01", last)
    parts = []
    for y in range(y0 + 1, int(last[:4]) + 1):
        cut = {s: df[df.index < f"{y}-01-01"] for s, df in teach.items()}
        m = learn({s: df for s, df in cut.items() if len(df)}, f"{y0}-01-01", f"{y - 1}-12-31")
        parts.append(trade(frames, m, f"{y}-01-01", min(f"{y}-12-31", last))["trades"])
    return summary(pd.concat(parts))
