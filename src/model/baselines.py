"""
Simple baselines the arrival classifier has to beat (no learning involved, except a lookup
of each shooter's success rate in the *training* games). Each works on an arrival table
(scripts/run_experiments.py: one row per shot with distance, made, shooter_id).

1. AlwaysMade   : every free throw goes in -> accuracy = league FT %
2. ShooterRate  : the shooter's FT % (training games only)
3. PhysicsRule  : made if the ball arrives within CLEAN_ENTRY_RADIUS_M (~11 cm) of the rim
                  center (it drops in without touching the rim); scored by the distance
"""

import numpy as np

from src.model.ballistics import CLEAN_ENTRY_RADIUS_M


class AlwaysMade:
    name = "always_made"

    def fit(self, table):
        return self

    def score(self, table):
        return np.ones(len(table))

    def predict(self, table):
        return np.ones(len(table), dtype=bool)


class ShooterRate:
    """Shooter's free-throw percentage, estimated on training games only (no leakage)."""

    name = "shooter_rate"

    def __init__(self, prior_strength=10.0):
        self.prior_strength = prior_strength      # shrink small samples toward the league average

    def fit(self, table):
        self.league_rate = table["made"].mean()
        grouped = table.groupby("shooter_id")["made"].agg(["sum", "count"])
        self.rate_by_shooter = (grouped["sum"] + self.prior_strength * self.league_rate) / (
            grouped["count"] + self.prior_strength)
        return self

    def score(self, table):
        return table["shooter_id"].map(self.rate_by_shooter).fillna(self.league_rate).to_numpy()

    def predict(self, table):
        return self.score(table) >= 0.5


class PhysicsRule:
    """Made if the ball arrives at rim height within the clean-entry radius of the rim center."""

    name = "physics_rule"

    def __init__(self, radius=CLEAN_ENTRY_RADIUS_M):
        self.radius = radius

    def fit(self, table):
        return self

    def score(self, table):
        return -table["distance"].to_numpy()          # closer to the center = more likely made

    def predict(self, table):
        return table["distance"].to_numpy() < self.radius
