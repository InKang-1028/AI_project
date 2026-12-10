"""
P(made) from how the ball arrives at rim height - the model of the video analysis (run_model.py).

Input: where the ball's center crosses rim height (front/back depth, left/right, distance
from the rim center) and the entry angle, measured from the flight before the rim
(src/report/measure.py). Release values (launch angle, speed, apex) are left out: they
depend on the shooter's body and style, and a shooter far outside the NBA range (e.g. a
63 degree launch) must not confuse the model when the ball arrives in the middle of the rim.

Trained on NBA free throws only (scripts/train_arrival_model.py), on video-like copies
(src/model/video_noise.py) so the measurement noise of phone videos is part of the training.

Two physics rules on top of the learned model:
    - farther from the rim center = less likely to go in (monotonic constraint on distance);
    - a ball arriving farther than rim radius + ball radius (35 cm) cannot touch the rim:
      beyond that plus a measurement margin (5 cm), and without the backboard, it is a sure
      miss (P = 0). NBA players hardly ever miss that far, so the data alone cannot teach it.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.common.constants import BALL_RADIUS_M, RIM_RADIUS_M, SEED

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "arrival_classifier.joblib"
FEATURES = ["distance", "depth", "entry_angle_deg"]
MONOTONIC = [-1, 0, 0]                       # P(made) can only fall with the distance from the rim center
RIM_CONTACT_M = RIM_RADIUS_M + BALL_RADIUS_M  # ~0.35 m: farther than this the ball cannot touch the rim
MEASUREMENT_MARGIN_M = 0.05
SURE_MISS_M = RIM_CONTACT_M + MEASUREMENT_MARGIN_M


def arrival_features(depth, lateral, entry_angle_deg):
    """Model inputs of one shot. Without the behind camera (lateral NaN) the distance is |depth|."""
    distance = float(np.hypot(depth, lateral if np.isfinite(lateral) else 0.0))
    return [distance, float(depth), float(entry_angle_deg)]


def make_model(random_state=SEED):
    return HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=400, min_samples_leaf=40, l2_regularization=1.0,
        class_weight="balanced", early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
        random_state=random_state, monotonic_cst=MONOTONIC)


class ArrivalClassifier:
    def __init__(self, model=None):
        self.model = model

    def fit(self, table, random_state=SEED):
        """table: DataFrame with FEATURES and 'made'."""
        self.model = make_model(random_state).fit(table[FEATURES].to_numpy(), table["made"].to_numpy())
        return self

    def probability(self, depth, lateral, entry_angle_deg, backboard=False):
        """P(made) of one shot from its arrival at rim height (NaN if it was not measured)."""
        features = arrival_features(depth, lateral, entry_angle_deg)
        if not np.all(np.isfinite(features)):
            return float("nan")
        if features[0] > SURE_MISS_M and not backboard:
            return 0.0
        return float(self.model.predict_proba(np.array([features]))[0, 1])

    def probabilities(self, table):
        """P(made) for every row of a table with FEATURES and 'backboard' (same rules as probability())."""
        features = table[FEATURES].to_numpy(dtype=float)
        result = self.model.predict_proba(np.nan_to_num(features))[:, 1]
        result[(features[:, 0] > SURE_MISS_M) & ~table["backboard"].to_numpy(dtype=bool)] = 0.0
        result[~np.all(np.isfinite(features), axis=1)] = np.nan
        return result

    def save(self, path=MODEL_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "features": FEATURES}, path)

    @classmethod
    def load(cls, path=MODEL_PATH):
        stored = joblib.load(path)
        if stored.get("features") != FEATURES:
            raise ValueError(f"{path} was trained on other features: {stored.get('features')}")
        return cls(stored["model"])
