"""
Ballistic fit of a free throw (gravity is known, so every axis is a linear fit):

    along(t)   = a0 + a1 t
    lateral(t) = b0 + b1 t
    height(t)  = c0 + c1 t - g t^2 / 2

and where the fitted parabola falls through rim height.
"""

import numpy as np

from src.common.constants import BALL_RADIUS_M, GRAVITY_MPS2, RIM_HEIGHT_M, RIM_RADIUS_M

# The ball center must pass this close to the rim center to drop without touching the rim.
CLEAN_ENTRY_RADIUS_M = RIM_RADIUS_M - BALL_RADIUS_M   # about 0.11 m

MIN_FRAMES_FOR_FIT = 2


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
