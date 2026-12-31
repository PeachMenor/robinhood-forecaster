"""The training loop: 100 stocks forecast each trading morning through Layers 1-3, scored when due,
and what worked fed back into those layers. Layer 4 (forecast/final.py) opens when the user says so."""
from pathlib import Path

DIR = Path(__file__).resolve().parents[2] / "private" / "training"
# Trading days each forecast runs, the first one being the day it was made: 1d is that day's open to its close.
LENGTHS = {"1d": 1, "3d": 3, "1w": 5, "1m": 21, "3m": 63}
TOP = 10                 # the most confident calls of each day, the ones the 75% goal is about
COST_PCT = 0.10          # round trip
