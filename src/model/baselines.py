"""
Simple baselines the trained classifier has to beat (no learning involved,
except a lookup of each shooter's success rate in the *training* games).

1. AlwaysMade      : every free throw goes in -> accuracy = league FT %
2. ShooterRate     : made if the shooter's FT % (training games only) >= 50 %
3. PhysicsRule     : made if the parabola crosses rim height within
                     CLEAN_ENTRY_RADIUS_M (~11 cm) of the rim center
"""

import numpy as np
import pandas as pd

from src.model.features import CLEAN_ENTRY_RADIUS_M


class AlwaysMade:
    name = "always_made"

    def fit(self, feature_table):
        return self

    def predict_proba(self, feature_table):
        return np.ones(len(feature_table))


class ShooterRate:
    """Shooter's free-throw percentage, estimated on training games only (no leakage)."""

    name = "shooter_rate"

    def __init__(self, prior_strength=10.0):
        # Shrink small samples toward the league average (Bayesian smoothing).
        self.prior_strength = prior_strength

    def fit(self, feature_table):
        shots = feature_table.drop_duplicates("shot_id")
        self.league_rate = shots["made"].mean()
        grouped = shots.groupby("shooter_id")["made"].agg(["sum", "count"])
        self.rate_by_shooter = (grouped["sum"] + self.prior_strength * self.league_rate) / (
            grouped["count"] + self.prior_strength
        )
        return self

    def predict_proba(self, feature_table):
        return feature_table["shooter_id"].map(self.rate_by_shooter).fillna(self.league_rate).to_numpy()


class PhysicsRule:
    """Made if the predicted rim-plane crossing lies within the clean-entry radius."""

    name = "physics_rule"

    def __init__(self, radius=CLEAN_ENTRY_RADIUS_M):
        self.radius = radius

    def fit(self, feature_table):
        return self

    def score(self, feature_table):
        """Larger = more likely made (negative miss distance)."""
        if "entry_distance" in feature_table and feature_table["entry_distance"].notna().any():
            distance = feature_table["entry_distance"]
        else:
            distance = feature_table["entry_along"].abs()
        return -distance.fillna(10.0).to_numpy()

    def predict_proba(self, feature_table):
        # Hard rule -> 0/1 "probability".
        return (-self.score(feature_table) < self.radius).astype(float)


def shooter_rate_table(feature_table):
    """Per-shooter made rate on the given (training) rows."""
    shots = feature_table.drop_duplicates("shot_id")
    return pd.DataFrame(shots.groupby("shooter_id")["made"].agg(["mean", "count"]))
