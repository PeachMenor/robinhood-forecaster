"""The direction model: the chance a stock closes higher than the open it is entered at.

One logistic regression per length on Layer 2's price signals, plus Layer 2's other evidence
(news, analysts, insiders, funds ...), each source with its own weight. The price part is fitted
on past years; the evidence weights can only be learned from live forecasts, because old news
and old analyst views cannot be replayed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..knowledge import technicals as tech
from ..knowledge.evidence import TOTAL_NUDGE_CAP
from . import DIR, LENGTHS

FEATURES = tech.SIGNALS + ["ret1", "ret5", "ret21", "ma20_gap", "volatility", "from_high"]
# Starting weights: small, because none of these has been tested yet.
EVIDENCE = {"news_web": 0.10, "news_yahoo": 0.05, "sector": 0.03, "analysts": 0.03, "earnings": 0.03,
            "fundamentals": 0.03, "insiders": 0.03, "funds_13f": 0.03}
FILE = DIR / "model.json"


def features(df: pd.DataFrame, spy: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """One row per bar, from prices up to that bar only."""
    s = tech.signal_frame(df, spy, vix)
    c, daily = s["close"], (s["vol20"] / math.sqrt(252)).clip(lower=0.003)
    out = s[tech.SIGNALS].copy()
    out["ret1"] = np.tanh(c.pct_change() / daily / 2)
    out["ret5"] = np.tanh(c.pct_change(5) / daily / math.sqrt(5) / 2)
    out["ret21"] = np.tanh(c.pct_change(21) / daily / math.sqrt(21) / 2)
    out["ma20_gap"] = np.tanh((c / c.rolling(20).mean() - 1) / daily / 4)
    out["volatility"] = np.log(s["vol20"].clip(lower=0.05) / 0.3)
    out["from_high"] = np.tanh((c / s["high52"] - 1) / 0.2)
    out["vol20"] = s["vol20"]
    out[s["sma200"].isna()] = np.nan
    return out


# ---- fitting ---------------------------------------------------------------

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def newton(X: np.ndarray, y: np.ndarray, prior: np.ndarray, precision: np.ndarray, w=None,
           offset=0.0, steps: int = 12) -> np.ndarray:
    """Logistic regression pulled toward `prior`; `precision` says how hard, per coefficient."""
    b, w = prior.astype(float).copy(), np.ones(len(y)) if w is None else w
    for _ in range(steps):
        p = sigmoid(X @ b + offset)
        g = X.T @ (w * (p - y)) + precision * (b - prior)
        H = (X * (w * p * (1 - p))[:, None]).T @ X + np.diag(precision)
        step = np.linalg.solve(H, g)
        b -= step
        if np.abs(step).max() < 1e-6:
            break
    return b


def fit_price(X: np.ndarray, y: np.ndarray, ridge: float) -> dict:
    mean, std = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mean) / std]
    pull = np.r_[1e-6, np.full(X.shape[1], ridge * len(X))]
    b = newton(Z, y, np.zeros(Z.shape[1]), pull)
    return {"mean": mean.tolist(), "std": std.tolist(), "coef": b.tolist()}


def price_logit(m: dict, X: np.ndarray) -> np.ndarray:
    """Signals are held within 3 standard deviations of what the model was fitted on: a stock far
    wilder than any it has seen is no reason to be surer."""
    b = np.asarray(m["coef"])
    return b[0] + np.clip((X - np.asarray(m["mean"])) / np.asarray(m["std"]), -3, 3) @ b[1:]


def honest(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(shift, slope) that scale confidence to what forecasts of unseen years turned out to be worth.
    The slope never drops to zero, so the order of the stocks is kept."""
    _, slope = newton(np.c_[np.ones(len(z)), z], y, np.array([0.0, 1.0]), np.full(2, 1e-3 * len(z)))
    slope = float(np.clip(slope, 0.1, 1.0))
    shift = newton(np.ones((len(z), 1)), y, np.zeros(1), np.full(1, 1e-6), offset=slope * z)[0]
    return float(shift), slope


def start_evidence() -> dict:
    return {"slope": 1.0, "shift": 0.0, "weights": dict(EVIDENCE)}


def combine(z: np.ndarray, E: np.ndarray, ev: dict) -> np.ndarray:
    """Price logit plus the evidence nudge. E holds scores -1..1 in EVIDENCE order, 0 where unknown."""
    nudge = E @ np.array([ev["weights"][k] for k in EVIDENCE])
    return sigmoid(ev["slope"] * z + ev["shift"] + np.clip(nudge, -TOTAL_NUDGE_CAP, TOTAL_NUDGE_CAP))


def fit_evidence(z: np.ndarray, E: np.ndarray, y: np.ndarray, row_weight: float) -> dict:
    """Weights learned from live results. 100 stocks on one day move together and long forecasts
    overlap, so each row counts for a fraction (row_weight) of an independent result."""
    X = np.c_[z, np.ones(len(z)), E]
    prior = np.array([1.0, 0.0, *EVIDENCE.values()])
    pull = np.array([20.0, 50.0, *[50.0] * len(EVIDENCE)])
    b = newton(X, y, prior, pull, np.full(len(y), row_weight))
    return {"slope": float(np.clip(b[0], 0, 2)), "shift": float(np.clip(b[1], -.3, .3)),
            "weights": {k: float(np.clip(v, -.1, .3)) for k, v in zip(EVIDENCE, b[2:])}}


def expected_move(p, vol20, n: int):
    """Percent. The typical size of a move for this stock and length, tilted by the odds."""
    return (2 * p - 1) * 0.8 * vol20 * math.sqrt(n / 252) * 100


# ---- storage ---------------------------------------------------------------

def load(path: Path = FILE) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def save(model: dict, path: Path = FILE) -> None:
    """The live model, plus a numbered copy so any past version can be looked at again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.parent / "models"
    old.mkdir(exist_ok=True)
    text = json.dumps(model, indent=1)
    (old / f"v{model['version']}.json").write_text(text)
    path.write_text(text)


def source_multipliers(horizon: str, model: dict | None = None) -> dict[str, float]:
    """How much Layer 2's evidence sources should count for a live call, from what training kept.
    1.0 until a change has proved itself; 0 for a source that turned out useless."""
    model = model or load()
    length = {"short": "1w", "medium": "1m", "long": "3m"}[horizon]
    if not model or length not in model["lengths"]:
        return {}
    w = model["lengths"][length]["evidence"]["weights"]
    return {k: round(min(1.5, max(0.0, w[k] / v)), 3) for k, v in EVIDENCE.items()}


assert set(LENGTHS) >= {"1w", "1m", "3m"}
