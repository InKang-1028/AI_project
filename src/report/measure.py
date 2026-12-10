"""
1. Measure (physics): a parabola fitted to each shot's contact-free flight -> launch angle,
speed, apex, entry angle, depth error (short / long), left / right error.
"""

import numpy as np

from src.common.constants import GRAVITY_MPS2, RELEASE_HEIGHT_M
from src.common.trajectory import Trajectory
from src.model.features import fit_ballistic, rim_crossing_time


CONTACT_FREE_ALONG_M = 0.35          # the ball cannot touch the rim farther than this from its center

MIN_FIT_FRAMES = 5

# A fit outside these limits is not a clean free-throw flight (tracking glitch, rebound, ...);
# about 3 % of the NBA shots fail them.
MAX_RELEASE_HEIGHT_ERROR_M = 0.3     # the fitted height at t = 0 must be close to RELEASE_HEIGHT_M

RELEASE_ALONG_RANGE_M = (3.3, 5.0)   # distance to the rim center at release

MAX_FIT_RMSE_M = 0.15

def contact_free_flight(trajectory):
    """Frames after release and before the ball first comes near the rim."""
    flight = trajectory.after_release()
    near_rim = np.flatnonzero(flight.along < CONTACT_FREE_ALONG_M)
    keep = np.arange(len(flight.t)) < (near_rim[0] if len(near_rim) else len(flight.t))
    keep &= np.isfinite(flight.height) & np.isfinite(flight.along)
    return Trajectory(flight.t[keep], flight.along[keep], flight.lateral[keep], flight.height[keep],
                      flight.made, flight.shot_id, dict(flight.meta))

def _derived(params, gravity=GRAVITY_MPS2):
    """Launch / entry quantities of a fitted parabola."""
    a0, a1 = params["along"]
    b0, b1 = params["lateral"]
    c0, c1 = params["height"]
    horizontal_speed = -a1
    lateral_speed = b1 if np.isfinite(b1) else 0.0
    values = {
        "release_height": c0,
        "release_speed": float(np.sqrt(horizontal_speed ** 2 + c1 ** 2 + lateral_speed ** 2)),
        "launch_angle_deg": float(np.degrees(np.arctan2(c1, horizontal_speed))),
        "apex_height": c0 + c1 ** 2 / (2 * gravity) if c1 > 0 else c0,
        "entry_angle_deg": np.nan, "depth": np.nan, "lateral": np.nan,
    }
    entry_time = rim_crossing_time(params, gravity)
    if np.isfinite(entry_time):
        values["entry_angle_deg"] = float(np.degrees(np.arctan2(gravity * entry_time - c1, abs(horizontal_speed))))
        values["depth"] = a0 + a1 * entry_time
        if np.isfinite(b0) and np.isfinite(b1):
            values["lateral"] = b0 + b1 * entry_time
    return values

def check_flight(params, rmse):
    """Reason why this fit is not a clean free-throw flight, or None if it is."""
    if abs(params["height"][0] - RELEASE_HEIGHT_M) > MAX_RELEASE_HEIGHT_ERROR_M:
        return f"does not start at release height ({params['height'][0]:.2f} m)"
    if not RELEASE_ALONG_RANGE_M[0] <= params["along"][0] <= RELEASE_ALONG_RANGE_M[1]:
        return f"released {params['along'][0]:.2f} m from the rim, not from the free-throw line"
    if rmse > MAX_FIT_RMSE_M:
        return f"not a clean parabola (fit error {rmse * 100:.0f} cm)"
    return None

def measure_shot(trajectory, return_reason=False):
    """
    Fitted parabola parameters + measurements of one shot, or None if it
    cannot be fitted or is not a clean free-throw flight (with
    return_reason=True: (None, reason)).
    """
    def rejected(reason):
        return (None, reason) if return_reason else None

    flight = contact_free_flight(trajectory)
    if len(flight.t) < MIN_FIT_FRAMES:
        return rejected(f"only {len(flight.t)} flight frames")
    params, rmse = fit_ballistic(flight.t, flight.along, flight.lateral, flight.height)
    if not np.all(np.isfinite(np.concatenate([params["along"], params["height"]]))):
        return rejected("fit failed")
    reason = check_flight(params, rmse)
    if reason:
        return rejected(reason)
    measurements = _derived(params)
    measurements.update(fit_rmse=rmse, frames=len(flight.t), has_lateral=flight.has_lateral)
    return ((params, measurements), None) if return_reason else (params, measurements)
