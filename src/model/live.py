"""P(made) while the ball is in the air: the classifier applied to the frames seen so far."""

import numpy as np
import pandas as pd

from src.common.trajectory import Trajectory


def probabilities_over_time(classifier, trajectory, step_s=0.04, max_time=0.9):
    """P(made) after each observation time -> DataFrame(obs_time, probability, variant)."""
    rows = []
    for obs_time in np.arange(step_s, max_time + 1e-9, step_s):
        observed = trajectory.after_release(obs_time)
        if np.isfinite(observed.height).sum() < 2:
            continue
        # Drop missed detections before the fit.
        finite = np.isfinite(observed.height) & np.isfinite(observed.along)
        clean = Trajectory(observed.t[finite], observed.along[finite], observed.lateral[finite],
                           observed.height[finite], trajectory.made, trajectory.shot_id, trajectory.meta)
        probability, variant = classifier.predict_trajectory(clean, obs_time)
        rows.append({"obs_time": round(float(obs_time), 3), "probability": probability, "variant": variant})
    return pd.DataFrame(rows)


def live_probability(classifier, trajectory, decision_time):
    """P(made) the model gives `decision_time` seconds after release."""
    probabilities = probabilities_over_time(classifier, trajectory, max_time=decision_time)
    return float(probabilities["probability"].iloc[-1]) if len(probabilities) else np.nan
