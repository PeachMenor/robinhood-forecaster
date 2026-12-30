"""The eval loop: tune and calibrate the signal model on history until its confidence is honest.

For every stock in the universe and every week of history, the technical signals are
computed with data up to that day only, a long trade is planned with the same entry,
target and stop rules as live calls, and the trade is walked forward to see whether it
hit the target, hit the stop or expired. That gives thousands of past trades.

The loop, per horizon:
  1. Walk forward: the second half of history is cut into FOLDS periods. Each period is
     tested by a model trained only on what came before it (with a gap the length of the
     horizon, so no trade straddles the two). The test therefore crosses bull markets,
     sell-offs and volatility spikes, not one lucky stretch.
  2. Try weight sets for the signals. Score each on the training trades: the win rate and
     average return of the trades it is most confident about.
  3. Calibrate the best: map the model's raw score to the win rate actually seen (binned,
     forced to rise with the score, pulled toward the average when bins are small), once
     overall and once per market state (uptrend/downtrend x calm/volatile), each state
     pulled toward the overall curve. A 70% in a volatile downtrend means what history in
     volatile downtrends says, not what the average market says.
  4. Test on the walk-forward periods: when it says 70-80%, does it win 70-80% of the time?
     Checked overall, in each market state, and in the most recent period (drift).
  5. Stop when the test confirms a 70%+ bucket with enough trades and a positive average
     return, the latest period still makes money, and the pass repeats from other random starts. Otherwise widen the evidence (more
     stocks, then longer history) and repeat. Market states where the model failed, or
     never reached the bar out of sample, are marked so live calls there are watch items only.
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
MIN_STATE_TRADES = 15     # out-of-sample trades at the bar before a market state counts as tested
MIN_PASS_WEEKS = 20       # a horizon passes only on trades spread over this many different weeks
MIN_DRIFT_TRADES = 10     # a latest period losing money over this many trades is drift
MIN_STATE_WEEKS = 8       # ... spread over at least this many different weeks: 40 stocks bought in
                          # the same crash week are one bet on one rebound, not 40 pieces of evidence
TOP_SETS = 10             # the model averages the best weight sets of the search, not just the winner
RESTARTS = 5              # the whole test is repeated from this many random starts ...
MIN_RESTARTS_MET = 4      # ... and must pass in at least this many: one pass can be luck
FOLDS = 4                 # walk-forward test periods
TEST_SHARE = 0.5          # ... covering the second half of history
STEP_BARS = 5             # one sample a week
CAL_BINS = 20
CAL_PRIOR = 10            # pseudo-trades pulling small bins toward the average
THRESHOLD_LIFT = 0.03     # trade bar: 70%, or the average trade's win rate + 3 points if that is higher

DEFAULT_WEIGHTS = {"trend": 1.0, "momentum": 1.0, "rsi": 0.5, "room": 0.5, "rel_strength": 0.75, "regime": 0.75,
                   "vol_regime": 0.5, "vix_trend": 0.5}
_Z = {"vol_regime": 0.0, "vix_trend": 0.0}
PRESETS = [
    DEFAULT_WEIGHTS,
    {"trend": 1.5, "momentum": 1.0, "rsi": 0.0, "room": 0.25, "rel_strength": 1.0, "regime": 1.0, **_Z},   # trend following
    {"trend": 0.25, "momentum": -0.5, "rsi": 1.5, "room": 1.0, "rel_strength": 0.0, "regime": 0.5, **_Z},  # mean reversion
    {"trend": 0.5, "momentum": 1.5, "rsi": 0.0, "room": 0.5, "rel_strength": 1.5, "regime": 0.5, **_Z},    # relative momentum
    {"trend": 1.0, "momentum": 0.5, "rsi": 0.25, "room": 0.5, "rel_strength": 0.5, "regime": 1.0,
     "vol_regime": 1.0, "vix_trend": 1.0},                                                                   # volatility aware
]


def stages(stop_pct: float) -> list[dict]:
    core = sorted({s for v in market.CORE.values() for s in v})
    sectors = sorted(market.SECTORS.values())
    themes = sorted({s for v in market.THEMES.values() for s in v})
    # 10 years from the start: training sees the 2020 crash and the walk-forward test covers late
    # 2022 to now, including the 2025 volatility spike. The last stage adds 2008 where the data reaches it.
    return [
        {"name": "core theme stocks, 10 years", "symbols": core, "period": "10y"},
        {"name": "+ sector and theme ETFs, 10 years", "symbols": core + sectors + themes, "period": "10y"},
        {"name": "+ full history (back to 2008 and earlier)", "symbols": core + sectors + themes, "period": "max"},
    ]


# ---- sample building -------------------------------------------------------

@dataclass
class Samples:
    X: np.ndarray            # signals, one row per sample
    ret: np.ndarray          # long-trade return %, target/stop/expiry applied
    days: np.ndarray         # sample date as ordinal (for the time split)
    symbols: list[str] = field(default_factory=list)
    skipped: dict = field(default_factory=dict)
    state: np.ndarray | None = None   # market state per sample (technicals.STATES); None = one state

    def __len__(self):
        return len(self.ret)

    def states(self) -> np.ndarray:
        return self.state if self.state is not None else np.full(len(self), "all")


_SIG_CACHE: dict[tuple, object] = {}


TARGET_SCALES = [0.5, 0.75, 1.0]   # target distance as a share of the typical move (searched)
STOP_MODES = ["fixed", "support", "atr"]  # stop_pct from entry, below support, or sized to volatility


def build_samples(symbols: list[str], period: str, horizon: str, stop_pct: float,
                  loader=tech.load_bars, target_scale: float = 1.0, stop_mode: str = "fixed") -> Samples:
    spy = loader("SPY", period)
    try:
        vix = loader("^VIX", period)["Close"]
    except Exception:
        vix = None
    n_days = tech.HORIZON_BARS[horizon]
    X, R, D, ST, used, skipped = [], [], [], [], [], {}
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
        states = tech.market_states(df.index, spy, vix)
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
            ST.append(states[t])
        used.append(sym)
    if not X:
        raise ValueError("No samples: check the symbols and price data")
    return Samples(np.array(X), np.array(R), np.array(D), used, skipped, np.array(ST))


# ---- model, calibration, metrics ---------------------------------------------

def raw_scores(X: np.ndarray, weights: dict[str, float]) -> np.ndarray:
    w = np.array([weights.get(k, 0.0) for k in tech.SIGNALS])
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


def fit_calibration(raw: np.ndarray, win: np.ndarray, bins: int = CAL_BINS, prior: float = CAL_PRIOR,
                    like: Calibration | None = None) -> Calibration:
    """Quantile bins of the raw score -> observed win rate, shrunk toward the average and
    made non-decreasing (pool adjacent violators), so a higher score never means a lower chance.
    With `like` (the overall calibration), reuse its bins and shrink each bin toward its rate
    instead: used per market state, where there are fewer trades."""
    base = float(win.mean()) if len(win) else (like.base_rate if like else 0.5)
    if like is not None:
        edges = list(like.edges[:-1]) + [np.inf]
        anchors = list(like.win_rate)
    else:
        qs = np.unique(np.quantile(raw, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = list(qs) + [np.inf]
        anchors = [base] * len(edges)
    idx = np.searchsorted(np.array(edges), raw, side="left")
    rates, counts = [], []
    for b in range(len(edges)):
        m = idx == b
        n = int(m.sum())
        rates.append((win[m].sum() + prior * anchors[b]) / (n + prior))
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
    if threshold is None:
        threshold = target
    thr = np.asarray(threshold, dtype=float)
    shown = round(float(thr), 3) if thr.ndim == 0 else "per market state"
    m = conf >= thr
    n = int(m.sum())
    if not n:
        bar = f"{float(thr):.0%}" if thr.ndim == 0 else "the bar"
        return {"trades": 0, "met": False, "all_trades_win_rate": round(base_win, 3),
                "all_trades_avg_return_pct": round(base_avg, 2),
                "threshold": shown, "reason": f"the model never reaches {bar} out of sample"}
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
    return {"threshold": shown, "trades": n, "share_of_trades": round(n / len(ret), 3),
            "stated": round(stated, 3),
            "win_rate": round(win, 3), "avg_return_pct": round(avg, 2),
            "all_trades_win_rate": round(base_win, 3), "all_trades_avg_return_pct": round(base_avg, 2),
            "met": not reasons, "reason": "; ".join(reasons) or None}


def _top(raw: np.ndarray, ret: np.ndarray) -> np.ndarray:
    k = min(len(raw), max(MIN_BUCKET_TRADES, len(raw) // 10))
    return ret[np.argpartition(raw, len(raw) - k)[-k:]]


def _train_objective(raw: np.ndarray, ret: np.ndarray) -> float:
    """Skill: how much better the 10% of trades the model likes most win than the average
    trade, with a penalty if they also earn less than the average trade."""
    top = _top(raw, ret)
    lift = (top > 0).mean() - (ret > 0).mean()
    return float(lift) - (0.0 if top.mean() > ret.mean() else 0.1)


def random_weights(rng: np.random.Generator) -> dict[str, float]:
    w = rng.uniform(-0.5, 1.5, len(tech.SIGNALS))
    return {k: round(float(v), 3) for k, v in zip(tech.SIGNALS, w)}


def _search(X: np.ndarray, ret: np.ndarray, trials: int, seed: int) -> tuple[float, dict]:
    """Try weight sets and average the TOP_SETS best. The single best set of a random search is
    mostly luck and changes with the seed; the average of the good ones is far steadier."""
    rng = np.random.default_rng(seed)
    tried = []
    for i in range(trials):
        w = PRESETS[i] if i < len(PRESETS) else random_weights(rng)
        v = np.array([w.get(k, 0.0) for k in tech.SIGNALS])
        tried.append((_train_objective(raw_scores(X, w), ret), v / (np.abs(v).sum() or 1.0)))
    tried.sort(key=lambda x: -x[0])
    mean = np.mean([v for _, v in tried[:min(TOP_SETS, max(1, trials // 5))]], axis=0)
    w = {k: round(float(v), 4) for k, v in zip(tech.SIGNALS, mean)}
    return _train_objective(raw_scores(X, w), ret), w


def _fit(X: np.ndarray, ret: np.ndarray, st: np.ndarray, weights: dict, target: float) -> dict:
    """Overall and per-state calibration and trade bars for one set of weights."""
    raw = raw_scores(X, weights)
    win = ret > 0
    cal = fit_calibration(raw, win)
    out = {"cal": cal, "bar": round(max(target, cal.base_rate + THRESHOLD_LIFT), 3), "states": {}}
    for name in np.unique(st):
        m = st == name
        sc = fit_calibration(raw[m], win[m], like=cal)
        out["states"][str(name)] = {"cal": sc, "bar": round(max(target, sc.base_rate + THRESHOLD_LIFT), 3),
                                    "trades": int(m.sum())}
    return out


def _apply(fit: dict, raw: np.ndarray, st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    conf, bar = fit["cal"].apply(raw), np.full(len(raw), fit["bar"])
    conf = np.array(conf, dtype=float)
    for name, f in fit["states"].items():
        m = st == name
        if m.any():
            conf[m] = f["cal"].apply(raw[m])
            bar[m] = f["bar"]
    return conf, bar


def _period_stats(conf, bar, ret, days=None) -> dict:
    m = conf >= bar
    n = int(m.sum())
    weeks = int(len(np.unique(days[m] // 7))) if days is not None else n
    return {"trades": int(len(ret)), "at_bar": n, "weeks": weeks,
            "win_rate": round(float((ret[m] > 0).mean()), 3) if n else None,
            "avg_return_pct": round(float(ret[m].mean()), 2) if n else None,
            "all_win_rate": round(float((ret > 0).mean()), 3) if len(ret) else None}


def _state_verdict(stats: dict, target: float) -> str:
    """ok, untested (too few trades or weeks at the bar), blocked (lost money or won far too
    rarely), or no_edge (won no more often than every trade in that state: the market did the
    work, not the model)."""
    if stats["at_bar"] < MIN_STATE_TRADES or stats.get("weeks", MIN_STATE_WEEKS) < MIN_STATE_WEEKS:
        return "untested"
    if stats["avg_return_pct"] <= 0 or stats["win_rate"] < target - 2 * TOLERANCE:
        return "blocked"
    if stats.get("all_win_rate") is not None and stats["win_rate"] < stats["all_win_rate"] + MIN_LIFT:
        return "no_edge"
    return "ok"


def evaluate_horizon(s: Samples, horizon: str, trials: int = 150, seed: int = 7,
                     target: float = TARGET_CONF) -> dict:
    gap = tech.HORIZON_BARS[horizon] * 7 // 5 + 1                  # trading days -> calendar days
    st = s.states()
    start = float(np.quantile(s.days, 1 - TEST_SHARE))
    bounds = list(np.quantile(s.days[s.days > start], np.linspace(0, 1, FOLDS + 1)))
    bounds[0], bounds[-1] = start, float(s.days.max()) + 1
    conf = np.full(len(s), np.nan)
    bar = np.full(len(s), np.nan)
    folds, first = [], None
    for k in range(FOLDS):
        train = s.days <= bounds[k] - gap
        test = (s.days > bounds[k]) & (s.days <= bounds[k + 1]) if k < FOLDS - 1 else s.days > bounds[k]
        if train.sum() < 2 * MIN_BUCKET_TRADES or not test.any():
            continue
        score, w = _search(s.X[train], s.ret[train], trials, seed + k)
        f = _fit(s.X[train], s.ret[train], st[train], w, target)
        conf[test], bar[test] = _apply(f, raw_scores(s.X[test], w), st[test])
        if first is None:
            top = _top(raw_scores(s.X[train], w), s.ret[train])
            first = {"objective": score, "top_win": float((top > 0).mean()), "top_avg": float(top.mean()),
                     "train_trades": int(train.sum())}
        d0, d1 = date.fromordinal(int(s.days[test].min())), date.fromordinal(int(s.days[test].max()))
        folds.append({"period": f"{d0} to {d1}", **_period_stats(conf[test], bar[test], s.ret[test], s.days[test])})
    if first is None:
        raise ValueError("Not enough history for a walk-forward test")
    oos = ~np.isnan(conf)
    c, b, r, so, do = conf[oos], bar[oos], s.ret[oos], st[oos], s.days[oos]
    check = high_conf_check(c, r, target=target, threshold=b)
    check["weeks"] = int(len(np.unique(do[c >= b] // 7)))
    if check["trades"] and check["weeks"] < MIN_PASS_WEEKS:
        check["met"] = False
        check["reason"] = "; ".join(x for x in [check.get("reason"), f"trades bunched in only {check['weeks']} "
                                               f"different weeks (need {MIN_PASS_WEEKS})"] if x)
    # Drift: in the most recent period the trades the model takes must still earn money and win
    # within 10 points of the target. (Beating every trade is required overall and per state;
    # one period is too short to demand it.)
    last = folds[-1]
    drift = _state_verdict(last, target) == "blocked" or (
        last["at_bar"] >= MIN_DRIFT_TRADES and last["avg_return_pct"] <= 0)
    if drift:
        check["reason"] = "; ".join(x for x in [check.get("reason"),
                                               f"the latest period ({last['period']}) won {last['win_rate']:.0%}, "
                                               f"{last['avg_return_pct']:+.2f}% a trade at the bar"] if x)
        check["met"] = False
    state_oos = {}
    for name in np.unique(so):
        m = so == name
        stats = _period_stats(c[m], b[m], r[m], do[m])
        state_oos[str(name)] = {**stats, "verdict": _state_verdict(stats, target)}

    # The live model: weights and calibration refit on all history, after the test has judged the method.
    _, weights = _search(s.X, s.ret, trials, seed)
    final = _fit(s.X, s.ret, st, weights, target)
    states = {}
    if s.state is not None:
        for name, f in final["states"].items():
            v = state_oos.get(name, {"verdict": "untested", "at_bar": 0})
            states[name] = {"calibration": f["cal"].to_dict(), "trade_threshold": f["bar"],
                            "base_win_rate": f["cal"].base_rate, "history_trades": f["trades"],
                            "status": v["verdict"], "out_of_sample": v}
    return {"weights": weights, "calibration": final["cal"].to_dict(), "train_objective": round(first["objective"], 4),
            "train_top_win": round(first["top_win"], 3), "train_top_avg": round(first["top_avg"], 3),
            "train_trades": first["train_trades"], "test_trades": int(oos.sum()),
            "base_win_rate": round(float((s.ret > 0).mean()), 3),
            "base_avg_return_pct": round(float(s.ret.mean()), 2),
            "test_buckets": bucket_report(c, r), "folds": folds, "drift": drift,
            "states": states, "state_test": state_oos,
            "test_high_confidence": check, "met": check["met"], "trade_threshold": final["bar"],
            "max_confidence_available": round(max([max(final["cal"].win_rate)] +
                                                  [max(f["cal"].win_rate) for f in final["states"].values()]), 3)}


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
            if r["met"]:
                again = [evaluate_horizon(s, h, trials, seed=7 + 1000 * k, target=target)["test_high_confidence"]
                         for k in range(1, RESTARTS)]
                passed = 1 + sum(c["met"] for c in again)
                r["restarts"] = {"passed": passed, "of": RESTARTS, "win_rates": [
                    c.get("win_rate") for c in [r["test_high_confidence"], *again]]}
                if passed < MIN_RESTARTS_MET:
                    r["met"] = r["test_high_confidence"]["met"] = False
                    r["test_high_confidence"]["reason"] = (f"passed from only {passed} of {RESTARTS} random "
                                                           "starts, so the pass was partly luck")
            r.update(stage=stage["name"], symbols=len(s.symbols), period=stage["period"],
                     skipped=s.skipped or None)
            chk = r["test_high_confidence"]
            log(f"  {len(s)} trades; walk-forward at the bar: {chk.get('trades', 0)} trades, "
                f"win {chk.get('win_rate', 0):.0%} vs {chk['all_trades_win_rate']:.0%} for all trades -> "
                f"{'MET' if r['met'] else 'not met: ' + (chk.get('reason') or '')}")
            for name, x in r["states"].items():
                o = x["out_of_sample"]
                log(f"    {name}: {o.get('at_bar', 0)} trades in {o.get('weeks', 0)} weeks at the bar, win {o.get('win_rate') or 0:.0%} -> {x['status']}")
            results[h] = r
            if r["met"]:
                break
    out = {"created": date.today().isoformat(), "stop_pct": stop_pct, "target_confidence": target,
           "horizons": results}
    return out


def _run_one(kw: dict) -> dict:
    lines: list[str] = []
    out = run(**kw, log=lines.append)
    out["log"] = lines
    return out


def run_parallel(stop_pct: float = 20.0, target: float = TARGET_CONF, horizons=("short", "medium", "long"),
                 trials: int = 150, log=print) -> dict:
    """`run` with one process per horizon. Same results, sooner."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [{"stop_pct": stop_pct, "target": target, "horizons": (h,), "trials": trials} for h in horizons]
    merged: dict = {}
    with ProcessPoolExecutor(len(jobs)) as ex:
        for out in ex.map(_run_one, jobs):
            for line in out.pop("log"):
                log(line)
            merged = {**out, "horizons": {**merged.get("horizons", {}), **out["horizons"]}}
    return merged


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
                  *([f"- Repeated from {r['restarts']['of']} random starts: passed {r['restarts']['passed']}"]
                    if r.get("restarts") else []),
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
        pct = lambda v: "-" if v is None else f"{v:.0%}"
        ret = lambda v: "-" if v is None else f"{v:+.2f}%"
        if r.get("folds"):
            lines += ["", "Walk-forward periods (each tested by a model trained only on earlier data):", "",
                      "| Period | Trades | At the bar (weeks) | Won | Avg return | All trades won |",
                      "|---|---|---|---|---|---|"]
            lines += [f"| {f['period']} | {f['trades']} | {f['at_bar']} ({f.get('weeks', '-')}) | {pct(f['win_rate'])} | "
                      f"{ret(f['avg_return_pct'])} | {pct(f['all_win_rate'])} |" for f in r["folds"]]
            if r.get("drift"):
                lines.append("\n**Drift:** in the latest period the trades the model takes fell short.")
        if r.get("states"):
            lines += ["", "By market state (live calls in a state that is not ok are watch items only):", "",
                      "| Market state | Bar | Out-of-sample at the bar (weeks) | Won | Avg return | Status |",
                      "|---|---|---|---|---|---|"]
            for name, x in r["states"].items():
                o = x["out_of_sample"]
                lines.append(f"| {name} | {x['trade_threshold']:.0%} | {o.get('at_bar', 0)} ({o.get('weeks', 0)}) | "
                             f"{pct(o.get('win_rate'))} | {ret(o.get('avg_return_pct'))} | {x['status']} |")
        lines.append("")
    return "\n".join(lines)
