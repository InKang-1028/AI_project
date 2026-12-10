"""
Physics features of a free throw computed from the first `obs_time` seconds
after release.

Step 1 - ballistic fit (gravity is known, so every axis is a linear fit):
    along(t)   = a0 + a1 t
    lateral(t) = b0 + b1 t
    height(t)  = c0 + c1 t - g t^2 / 2
Step 2 - derived quantities (section 5.2 of the project plan):
    release speed, vertical / lateral launch angle, release height,
    predicted apex, predicted rim-plane crossing point, entry angle.

Acceleration is deliberately *not* a feature: after release it is just
gravity for every shot and would only add noise.

For 2-D input (side camera only) lateral is NaN and the lateral features are
NaN as well; `feature_names(use_lateral=False)` drops them.
"""

import numpy as np
import pandas as pd

from src.common.constants import BALL_RADIUS_M, GRAVITY_MPS2, RIM_HEIGHT_M, RIM_RADIUS_M

# Observation windows (seconds after release) used for training and evaluation.
# Every 0.04 s (one SportVU frame) so the app's live probability is smooth.
OBSERVATION_TIMES_S = [round(0.08 + 0.04 * step, 2) for step in range(19)]   # 0.08 ... 0.80

# The ball center must pass this close to the rim center to drop without touching the rim.
CLEAN_ENTRY_RADIUS_M = RIM_RADIUS_M - BALL_RADIUS_M   # about 0.11 m

MIN_FRAMES_FOR_FIT = 2

FEATURES_2D = [
    "obs_time",
    "num_frames",
    "release_height",
    "release_along",
    "release_speed",
    "launch_angle_deg",
    "apex_height",
    "entry_along",
    "entry_angle_deg",
    "entry_time",
    "fit_rmse",
]
FEATURES_LATERAL = ["lateral_angle_deg", "entry_lateral", "entry_distance"]


def feature_names(use_lateral=True):
    return FEATURES_2D + (FEATURES_LATERAL if use_lateral else [])


# ---------------------------------------------------------------------------
# Ballistic fit
# ---------------------------------------------------------------------------
def _line_fit(times, values):
    """Least-squares (intercept, slope) and residuals; NaN when not enough data."""
    finite = np.isfinite(values)
    if finite.sum() < MIN_FRAMES_FOR_FIT:
        return np.array([np.nan, np.nan]), np.full_like(values, np.nan)
    design = np.stack([np.ones(finite.sum()), times[finite]], axis=1)
    params, *_ = np.linalg.lstsq(design, values[finite], rcond=None)
    residuals = np.full_like(values, np.nan)
    residuals[finite] = values[finite] - design @ params
    return params, residuals


def fit_ballistic(times, along, lateral, height, gravity=GRAVITY_MPS2):
    """Return dict of fitted parameters {'along': (a0, a1), 'lateral': ..., 'height': (c0, c1)} and height RMSE."""
    along_params, _ = _line_fit(times, along)
    lateral_params, _ = _line_fit(times, lateral)
    # Move the known gravity term to the left side -> straight-line fit.
    height_params, height_residuals = _line_fit(times, height + 0.5 * gravity * times**2)
    rmse = float(np.sqrt(np.nanmean(height_residuals**2))) if np.isfinite(height_residuals).any() else np.nan
    return {"along": along_params, "lateral": lateral_params, "height": height_params}, rmse


def evaluate_ballistic(params, times, gravity=GRAVITY_MPS2):
    """Positions of the fitted parabola at `times` -> (along, lateral, height)."""
    along = params["along"][0] + params["along"][1] * times
    lateral = params["lateral"][0] + params["lateral"][1] * times
    height = params["height"][0] + params["height"][1] * times - 0.5 * gravity * times**2
    return along, lateral, height


def rim_crossing_time(params, gravity=GRAVITY_MPS2, rim_height=RIM_HEIGHT_M):
    """Time when the fitted parabola falls through rim height (descending root), or NaN."""
    c0, c1 = params["height"]
    discriminant = c1**2 - 2.0 * gravity * (rim_height - c0)
    if not np.isfinite(discriminant) or discriminant < 0:
        return np.nan
    return (c1 + np.sqrt(discriminant)) / gravity


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def extract_features(trajectory, obs_time, gravity=GRAVITY_MPS2):
    """
    Features from the frames with 0 <= t <= obs_time.
    Returns a dict (values may be NaN when the fit is impossible).
    """
    observed = trajectory.after_release(obs_time)
    times, along, lateral, height = observed.t, observed.along, observed.lateral, observed.height

    features = {name: np.nan for name in feature_names(use_lateral=True)}
    features["obs_time"] = obs_time
    features["num_frames"] = len(times)
    if len(times) < MIN_FRAMES_FOR_FIT:
        return features

    params, rmse = fit_ballistic(times, along, lateral, height, gravity)
    a0, a1 = params["along"]
    b0, b1 = params["lateral"]
    c0, c1 = params["height"]
    horizontal_speed = -a1                       # toward the rim is positive
    lateral_speed = b1 if np.isfinite(b1) else 0.0

    features.update(
        release_height=c0,
        release_along=a0,
        release_speed=float(np.sqrt(horizontal_speed**2 + c1**2 + lateral_speed**2)),
        launch_angle_deg=float(np.degrees(np.arctan2(c1, horizontal_speed))),
        apex_height=c0 + c1**2 / (2.0 * gravity) if c1 > 0 else c0,
        fit_rmse=rmse,
    )

    entry_time = rim_crossing_time(params, gravity)
    if np.isfinite(entry_time):
        entry_along = a0 + a1 * entry_time
        vertical_speed_at_entry = c1 - gravity * entry_time     # negative while falling
        features.update(
            entry_time=entry_time,
            entry_along=entry_along,
            entry_angle_deg=float(np.degrees(np.arctan2(-vertical_speed_at_entry, abs(horizontal_speed)))),
        )

    if observed.has_lateral:
        features["lateral_angle_deg"] = float(np.degrees(np.arctan2(b1, horizontal_speed)))
        if np.isfinite(entry_time):
            entry_lateral = b0 + b1 * entry_time
            features["entry_lateral"] = entry_lateral
            features["entry_distance"] = float(np.hypot(features["entry_along"], entry_lateral))
    return features


def build_feature_table(trajectories, observation_times=OBSERVATION_TIMES_S, drop_lateral=False):
    """
    One row per (shot, observation time) with features, label and ids.

    drop_lateral=True simulates a side camera only (E3: 2-D vs 3-D).
    """
    rows = []
    for trajectory in trajectories:
        if drop_lateral:
            trajectory = type(trajectory)(trajectory.t, trajectory.along, np.full_like(trajectory.along, np.nan),
                                          trajectory.height, trajectory.made, trajectory.shot_id, trajectory.meta)
        for obs_time in observation_times:
            row = extract_features(trajectory, obs_time)
            row.update(shot_id=trajectory.shot_id, made=trajectory.made,
                       game_id=trajectory.meta.get("game_id", ""), shooter_id=trajectory.meta.get("shooter_id", -1))
            rows.append(row)
    return pd.DataFrame(rows)
