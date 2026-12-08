"""The eval loop: tune and calibrate the signal model on history until its confidence is honest.

For every stock in the universe and every week of history, the technical signals are
computed with data up to that day only, a long trade is planned with the same entry,
target and stop rules as live calls, and the trade is walked forward to see whether it
hit the target, hit the stop or expired. That gives thousands of past trades.

The loop, per horizon:
  1. Split by date: the first 70% of history trains, the last 30% tests (with a gap the
     length of the horizon in between so no trade straddles the two).
  2. Try weight sets for the six signals. Score each on the training trades: the win
     rate and average return of the trades it is most confident about.
  3. Calibrate the best: map the model's raw score to the win rate actually seen
     (binned, forced to rise with the score, pulled toward the average when bins are small).
  4. Test on the held-out 30%: when it says 70-80%, does it win 70-80% of the time?
  5. Stop when the test confirms a 70%+ bucket with enough trades and a positive average
     return. Otherwise widen the evidence (more stocks, then longer history) and repeat.
     If every stage is exhausted, it says so: the honest answer is then that price data
     alone cannot support a 70% call, and the live loop must find it in news,
     fundamentals and fund moves, or pass.

Only long trades are scored: the profile allows no margin, so down calls mean "avoid".
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from . import market, technicals as tech

ROOT = Path(__file__).resolve().parent.parent.parent
PARAMS_FILE = ROOT / "private" / "memory" / "model_params.json"
REPORT_FILE = ROOT / "private" / "memory" / "eval_report.md"

TARGET_CONF = 0.70
TOLERANCE = 0.05          # a 70% bucket must win at least 65% out of sample
MIN_LIFT = 0.02           # ... and beat the average trade's win rate by 2 points (skill, not setup)
MIN_BUCKET_TRADES = 30
STEP_BARS = 5             # one sample a week
CAL_BINS = 20
CAL_PRIOR = 10            # pseudo-trades pulling small bins toward the average
THRESHOLD_LIFT = 0.03     # trade bar: 70%, or the average trade's win rate + 3 points if that is higher

DEFAULT_WEIGHTS = {"trend": 1.0, "momentum": 1.0, "rsi": 0.5, "room": 0.5, "rel_strength": 0.75, "regime": 0.75}
PRESETS = [
    DEFAULT_WEIGHTS,
    {"trend": 1.5, "momentum": 1.0, "rsi": 0.0, "room": 0.25, "rel_strength": 1.0, "regime": 1.0},   # trend following
    {"trend": 0.25, "momentum": -0.5, "rsi": 1.5, "room": 1.0, "rel_strength": 0.0, "regime": 0.5},  # mean reversion
    {"trend": 0.5, "momentum": 1.5, "rsi": 0.0, "room": 0.5, "rel_strength": 1.5, "regime": 0.5},    # relative momentum
]


def stages(stop_pct: float) -> list[dict]:
    core = sorted({s for v in market.CORE.values() for s in v})
    sectors = sorted(market.SECTORS.values())
    themes = sorted({s for v in market.THEMES.values() for s in v})
    return [
        {"name": "core theme stocks, 5 years", "symbols": core, "period": "5y"},
        {"name": "+ sector and theme ETFs, 5 years", "symbols": core + sectors + themes, "period": "5y"},
        {"name": "+ 10 years of history", "symbols": core + sectors + themes, "period": "10y"},
    ]


# ---- sample building -------------------------------------------------------

@dataclass
class Samples:
    X: np.ndarray            # signals, one row per sample
    ret: np.ndarray          # long-trade return %, target/stop/expiry applied
    days: np.ndarray         # sample date as ordinal (for the time split)
    symbols: list[str] = field(default_factory=list)
    skipped: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.ret)


_SIG_CACHE: dict[tuple, object] = {}


TARGET_SCALES = [0.5, 0.75, 1.0]   # target distance as a share of the typical move (searched)
STOP_MODES = ["fixed", "support"]  # stop_pct from entry, or just below the nearest support (searched)


def build_samples(symbols: list[str], period: str, horizon: str, stop_pct: float,
                  loader=tech.load_bars, target_scale: float = 1.0, stop_mode: str = "fixed") -> Samples:
    spy = loader("SPY", period)
    try:
        vix = loader("^VIX", period)["Close"]
    except Exception:
        vix = None
    n_days = tech.HORIZON_BARS[horizon]
    X, R, D, used, skipped = [], [], [], [], {}
    for sym in symbols:
        try:
            df = loader(sym, period)
        except Exception as e:
            skipped[sym] = str(e)
            continue
        if len(df) < 260 + n_days:
            skipped[sym] = "not enough history"
            continue
        key = (sym, period, len(df), str(df.index[-1]))
        if key not in _SIG_CACHE:
            _SIG_CACHE[key] = tech.signal_frame(df, spy, vix)
        sig = _SIG_CACHE[key]
        hi, lo, cl = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
        hv, lv = (s.to_numpy() for s in tech.swing_points(df))
        S = sig[tech.SIGNALS].to_numpy()
        atrs = sig["atr14"].to_numpy()
        for t in range(252, len(df) - n_days, STEP_BARS):
            if np.isnan(atrs[t]) or np.isnan(S[t]).any():
                continue
            res, sup = tech.levels_at(hv, lv, t, cl[t], atrs[t])
            lv_ = tech.trade_levels(cl[t], atrs[t], "up", horizon, stop_pct, res, sup, target_scale, stop_mode)
            out = tech.simulate(hi, lo, cl, t, n_days, "up", lv_["target"], lv_["stop"])
            if out is None:
                continue
            X.append(S[t])
            R.append(out[1])
            D.append(df.index[t].toordinal())
        used.append(sym)
    if not X:
        raise ValueError("No samples: check the symbols and price data")
    return Samples(np.array(X), np.array(R), np.array(D), used, skipped)


# ---- model, calibration, metrics ---------------------------------------------

def raw_scores(X: np.ndarray, weights: dict[str, float]) -> np.ndarray:
    w = np.array([weights[k] for k in tech.SIGNALS])
    return X @ w / (np.abs(w).sum() or 1.0)


@dataclass
class Calibration:
    edges: list[float]       # upper edge of each raw-score bin
    win_rate: list[float]
    counts: list[int]
    base_rate: float

    def apply(self, raw: np.ndarray | float) -> np.ndarray | float:
        idx = np.searchsorted(np.array(self.edges), raw, side="left")
        idx = np.clip(idx, 0, len(self.win_rate) - 1)
        out = np.array(self.win_rate)[idx]
        return float(out) if np.ndim(raw) == 0 else out

    def to_dict(self):
        return {"edges": self.edges, "win_rate": self.win_rate, "counts": self.counts, "base_rate": self.base_rate}

    @classmethod
    def from_dict(cls, d):
        return cls(d["edges"], d["win_rate"], d["counts"], d["base_rate"])


def fit_calibration(raw: np.ndarray, win: np.ndarray, bins: int = CAL_BINS, prior: float = CAL_PRIOR) -> Calibration:
    """Quantile bins of the raw score -> observed win rate, shrunk toward the average and
    made non-decreasing (pool adjacent violators), so a higher score never means a lower chance."""
    base = float(win.mean())
    qs = np.unique(np.quantile(raw, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = list(qs) + [np.inf]
    idx = np.searchsorted(np.array(edges), raw, side="left")
    rates, counts = [], []
    for b in range(len(edges)):
        m = idx == b
        n = int(m.sum())
        rates.append((win[m].sum() + prior * base) / (n + prior))
        counts.append(n)
    # pool adjacent violators, weighted by count
    blocks = [[r, c, [i]] for i, (r, c) in enumerate(zip(rates, counts))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            n = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / n if n else a[0], n, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    final = [0.0] * len(rates)
    for r, _, members in blocks:
        for m in members:
            final[m] = round(float(r), 4)
    edges_out = [float(e) if np.isfinite(e) else 1.0 for e in edges]
    return Calibration(edges_out, final, counts, round(base, 4))


def bucket_report(conf: np.ndarray, ret: np.ndarray) -> list[dict]:
    rows = []
    for lo, hi in [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        n = int(m.sum())
        if n:
            rows.append({"confidence": f"{lo:.0%}-{min(hi, 1):.0%}", "trades": n,
                         "win_rate": round(float((ret[m] > 0).mean()), 3),
                         "avg_return_pct": round(float(ret[m].mean()), 2),
                         "stated": round(float(conf[m].mean()), 3)})
    return rows


def high_conf_check(conf: np.ndarray, ret: np.ndarray, target: float = TARGET_CONF,
                    threshold: float | None = None) -> dict:
    """The test: trades the model rates 70%+ must win about that often, earn money, and do
    better than simply taking every trade (otherwise the 70% comes from the trade setup,
    not from the model picking well)."""
    base_win, base_avg = float((ret > 0).mean()), float(ret.mean())
    threshold = threshold or target
    m = conf >= threshold
    n = int(m.sum())
    if not n:
        return {"trades": 0, "met": False, "all_trades_win_rate": round(base_win, 3),
                "all_trades_avg_return_pct": round(base_avg, 2),
                "threshold": threshold, "reason": f"the model never reaches {threshold:.0%} out of sample"}
    win = float((ret[m] > 0).mean())
    avg = float(ret[m].mean())
    stated = float(conf[m].mean())
    reasons = []
    if n < MIN_BUCKET_TRADES:
        reasons.append(f"only {n} trades")
    if win < target - TOLERANCE:
        reasons.append(f"won {win:.0%}, below {target - TOLERANCE:.0%}")
    if avg <= 0:
        reasons.append("lost money on average")
    if win < base_win + MIN_LIFT or avg <= base_avg:
        reasons.append(f"no better than taking every trade ({base_win:.0%} win, {base_avg:+.2f}%)")
    return {"threshold": round(threshold, 3), "trades": n, "share_of_trades": round(n / len(ret), 3),
            "stated": round(stated, 3),
            "win_rate": round(win, 3), "avg_return_pct": round(avg, 2),
            "all_trades_win_rate": round(base_win, 3), "all_trades_avg_return_pct": round(base_avg, 2),
            "met": not reasons, "reason": "; ".join(reasons) or None}


def _top(raw: np.ndarray, ret: np.ndarray) -> np.ndarray:
    k = max(MIN_BUCKET_TRADES, len(raw) // 10)
    return ret[np.argsort(raw)[-k:]]


def _train_objective(raw: np.ndarray, ret: np.ndarray) -> float:
    """Skill: how much better the 10% of trades the model likes most win than the average
    trade, with a penalty if they also earn less than the average trade."""
    top = _top(raw, ret)
    lift = (top > 0).mean() - (ret > 0).mean()
    return float(lift) - (0.0 if top.mean() > ret.mean() else 0.1)


def random_weights(rng: np.random.Generator) -> dict[str, float]:
    w = rng.uniform(-0.5, 1.5, len(tech.SIGNALS))
    return {k: round(float(v), 3) for k, v in zip(tech.SIGNALS, w)}


def evaluate_horizon(s: Samples, horizon: str, trials: int = 150, seed: int = 7,
                     target: float = TARGET_CONF) -> dict:
    gap = tech.HORIZON_BARS[horizon] * 7 // 5 + 1                  # trading days -> calendar days
    split = np.quantile(s.days, 0.7)
    train = s.days <= split
    test = s.days > split + gap
    rng = np.random.default_rng(seed)
    best = None
    for i in range(trials):
        w = PRESETS[i] if i < len(PRESETS) else random_weights(rng)
        raw = raw_scores(s.X[train], w)
        score = _train_objective(raw, s.ret[train])
        if best is None or score > best[0]:
            best = (score, w)
    weights = best[1]
    cal = fit_calibration(raw_scores(s.X[train], weights), s.ret[train] > 0)
    threshold = round(max(target, cal.base_rate + THRESHOLD_LIFT), 3)
    test_conf = cal.apply(raw_scores(s.X[test], weights))
    check = high_conf_check(test_conf, s.ret[test], target=target, threshold=threshold)
    # Final calibration for live use: refit on all history once the test has passed judgement.
    final_cal = fit_calibration(raw_scores(s.X, weights), s.ret > 0)
    top = _top(raw_scores(s.X[train], weights), s.ret[train])
    return {"weights": weights, "calibration": final_cal.to_dict(), "train_objective": round(best[0], 4),
            "train_top_win": round(float((top > 0).mean()), 3), "train_top_avg": round(float(top.mean()), 3),
            "train_trades": int(train.sum()), "test_trades": int(test.sum()),
            "base_win_rate": round(float((s.ret > 0).mean()), 3),
            "base_avg_return_pct": round(float(s.ret.mean()), 2),
            "test_buckets": bucket_report(test_conf, s.ret[test]),
            "test_high_confidence": check, "met": check["met"], "trade_threshold": threshold,
            "max_confidence_available": round(float(max(final_cal.win_rate)), 3)}


# ---- the loop ----------------------------------------------------------------

def _setup_rank(r: dict, target: float = TARGET_CONF) -> tuple:
    reaches = r["train_top_win"] >= target and r["train_top_avg"] > 0
    return (reaches, r["train_top_avg"] if reaches else r["train_top_win"])


def run(stop_pct: float = 20.0, horizons=("short", "medium", "long"), trials: int = 150,
        loader=tech.load_bars, log=print, target: float = TARGET_CONF) -> dict:
    results: dict[str, dict] = {}
    for h in horizons:
        for stage in stages(stop_pct):
            log(f"[{h}] stage: {stage['name']} ({len(stage['symbols'])} symbols)")
            r, s = None, None
            for scale, mode in [(a, b) for a in TARGET_SCALES for b in STOP_MODES]:
                try:
                    cand_s = build_samples(stage["symbols"], stage["period"], h, stop_pct, loader, scale, mode)
                except ValueError as e:
                    log(f"  no samples: {e}")
                    break
                cand = evaluate_horizon(cand_s, h, trials, target=target)
                cand["target_scale"], cand["stop_mode"] = scale, mode
                # Choose the target and stop rule on training data only; the test set stays untouched.
                # Prefer setups whose top trades win 70%+ in training, then the best average return.
                if r is None or _setup_rank(cand, target) > _setup_rank(r, target):
                    r, s = cand, cand_s
            if r is None:
                continue
            r.update(stage=stage["name"], symbols=len(s.symbols), period=stage["period"],
                     skipped=s.skipped or None)
            chk = r["test_high_confidence"]
            log(f"  {len(s)} trades; out of sample at >= {r['trade_threshold']:.0%}: {chk.get('trades', 0)} trades, "
                f"win {chk.get('win_rate', 0):.0%} vs {chk['all_trades_win_rate']:.0%} for all trades -> "
                f"{'MET' if r['met'] else 'not met: ' + (chk.get('reason') or '')}")
            results[h] = r
            if r["met"]:
                break
    out = {"created": date.today().isoformat(), "stop_pct": stop_pct, "target_confidence": target,
           "horizons": results}
    return out


def save(result: dict, params: Path = PARAMS_FILE, report: Path = REPORT_FILE) -> None:
    params.parent.mkdir(parents=True, exist_ok=True)
    params.write_text(json.dumps(result, indent=1))
    with report.open("a") as f:
        f.write(report_markdown(result) + "\n")


def load_params(params: Path = PARAMS_FILE) -> dict | None:
    return json.loads(params.read_text()) if params.exists() else None


def report_markdown(result: dict) -> str:
    lines = [f"## Eval loop {result['created']} (stop {result['stop_pct']:g}%, target {result['target_confidence']:.0%})", ""]
    for h, r in result["horizons"].items():
        chk = r["test_high_confidence"]
        lines += [f"### {h}: {'target met' if r['met'] else 'target not met'} ({r['stage']})", "",
                  f"- Trades: {r['train_trades']} train, {r['test_trades']} test; average long trade wins "
                  f"{r['base_win_rate']:.0%}, returns {r['base_avg_return_pct']:+.2f}%",
                  f"- Highest calibrated confidence the model can give: {r['max_confidence_available']:.0%}",
                  f"- Trade bar: {r.get('trade_threshold', TARGET_CONF):.0%} calibrated confidence",
                  f"- Out of sample above the bar: {chk.get('trades', 0)} trades, win rate "
                  f"{chk.get('win_rate', 0):.0%}, average {chk.get('avg_return_pct', 0):+.2f}% "
                  f"(every test trade: {chk['all_trades_win_rate']:.0%}, "
                  f"{chk.get('all_trades_avg_return_pct', 0):+.2f}%)"
                  + (f". Not met: {chk['reason']}" if chk.get("reason") else ""),
                  f"- Target distance: {r.get('target_scale', 1.0):g} x typical move (ATR x sqrt(days)) "
                  f"when no resistance is in reach; stop: {r.get('stop_mode', 'fixed')}",
                  "- Weights: " + ", ".join(f"{k} {v:+.2f}" for k, v in r["weights"].items()), "",
                  "| Confidence | Test trades | Won | Avg return |", "|---|---|---|---|"]
        lines += [f"| {b['confidence']} | {b['trades']} | {b['win_rate']:.0%} | {b['avg_return_pct']:+.2f}% |"
                  for b in r["test_buckets"]]
        lines.append("")
    return "\n".join(lines)
