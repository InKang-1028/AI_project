"""
2. Reference (data): the 'good range' of each quantity is the middle 50 % (25th-75th percentile)
of made NBA free throws (models/shooting_reference.json, scripts/build_shooting_reference.py).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.report.measure import measure_shot


REFERENCE_PATH = Path(__file__).resolve().parents[2] / "models" / "shooting_reference.json"

REFERENCE_QUANTITIES = ["launch_angle_deg", "entry_angle_deg", "depth", "lateral", "apex_height", "release_speed"]

SPREAD_QUANTITIES = ["launch_angle_deg", "release_speed", "depth"]

def build_reference(trajectories, min_shots_per_shooter=20):
    """Percentiles of made shots + the typical within-shooter spread (from NBA data)."""
    rows = []
    for trajectory in trajectories:
        measured = measure_shot(trajectory)
        if measured is None:
            continue
        rows.append(dict(measured[1], made=trajectory.made, shooter_id=trajectory.meta.get("shooter_id", -1)))
    table = pd.DataFrame(rows)
    made = table[table["made"] == 1]
    reference = {"shots": int(len(table)), "made_shots": int(len(made)), "made_rate": float(table["made"].mean()),
                 "made_percentiles": {}, "shooter_spread": {}}
    for quantity in REFERENCE_QUANTITIES:
        values = made[quantity].dropna()
        reference["made_percentiles"][quantity] = {f"p{q}": float(np.percentile(values, q)) for q in (10, 25, 50, 75, 90)}
    reference["outside_share"] = {}
    for quantity in ("depth", "lateral"):
        band = reference["made_percentiles"][quantity]
        values = table[quantity].dropna()
        reference["outside_share"][quantity] = float(((values > band["p90"]) | (values < band["p10"])).mean())
    regular = table.groupby("shooter_id").filter(lambda group: len(group) >= min_shots_per_shooter)
    for quantity in SPREAD_QUANTITIES:
        spreads = regular.groupby("shooter_id")[quantity].std().dropna()
        reference["shooter_spread"][quantity] = {"median_std": float(spreads.median()), "shooters": int(len(spreads))}
    return reference, table

def load_reference(path=REFERENCE_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run scripts/build_shooting_reference.py first")
    return json.loads(Path(path).read_text())
