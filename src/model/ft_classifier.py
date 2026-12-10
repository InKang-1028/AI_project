"""
Free-throw outcome classifier: physics features -> made True / False.

Model: scikit-learn HistGradientBoostingClassifier
    - tree ensembles capture "too short AND too long both miss": the made zone
      is a narrow band in the middle of speed / angle space
    - handles NaN features natively (e.g. no rim crossing predicted yet)
    - shallow trees + early stopping against over-fitting
    - class_weight="balanced": ~77 % of free throws are made, so without
      re-weighting the model would almost always answer "made"

A single model covers every observation time: `obs_time` is itself a feature.
Two variants are trained: 3-D (NBA tracking / two cameras) and 2-D (side camera).
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.common.constants import SEED
from src.model.features import extract_features, feature_names

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "ft_classifier.joblib"
# Trained on video-like copies of the NBA shots (src/video_noise.py): use it for input from our videos.
# On video-like input it is a little better, on clean NBA tracking data a little worse.
VIDEO_MODEL_PATH = DEFAULT_MODEL_PATH.with_name("ft_classifier_video.joblib")


def video_model_path():
    """The video-trained model if it exists, else the default one."""
    return VIDEO_MODEL_PATH if VIDEO_MODEL_PATH.exists() else DEFAULT_MODEL_PATH
DECISION_THRESHOLD = 0.5


def make_model(random_state=SEED):
    return HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=400,
        min_samples_leaf=40,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=random_state,
    )


class FreeThrowClassifier:
    """Wraps the 2-D and 3-D gradient-boosting models."""

    def __init__(self):
        self.models = {}          # "3d" / "2d" -> fitted estimator
        self.feature_lists = {}

    # ------------------------------------------------------------------
    def fit(self, feature_table, variants=("3d", "2d"), random_state=SEED):
        for variant in variants:
            names = feature_names(use_lateral=(variant == "3d"))
            model = make_model(random_state)
            model.fit(feature_table[names].to_numpy(), feature_table["made"].to_numpy())
            self.models[variant] = model
            self.feature_lists[variant] = names
        return self

    def predict_proba(self, feature_table, variant="3d"):
        """Probability of 'made' for each row."""
        names = self.feature_lists[variant]
        return self.models[variant].predict_proba(feature_table[names].to_numpy())[:, 1]

    def predict(self, feature_table, variant="3d"):
        """True = made, False = missed."""
        return self.predict_proba(feature_table, variant) >= DECISION_THRESHOLD

    def predict_trajectory(self, trajectory, obs_time):
        """Probability for one trajectory observed up to `obs_time` (variant picked automatically)."""
        variant = "3d" if trajectory.has_lateral and "3d" in self.models else "2d"
        features = extract_features(trajectory, obs_time)
        row = np.array([[features[name] for name in self.feature_lists[variant]]], dtype=float)
        return float(self.models[variant].predict_proba(row)[0, 1]), variant

    # ------------------------------------------------------------------
    def save(self, path=DEFAULT_MODEL_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "feature_lists": self.feature_lists}, path)

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH):
        stored = joblib.load(path)
        classifier = cls()
        classifier.models = stored["models"]
        classifier.feature_lists = stored["feature_lists"]
        return classifier
