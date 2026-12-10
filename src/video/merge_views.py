"""
Merge the side view (along + height) and the behind view (lateral) into one
3-D trajectory in the common format.

The side camera is the reference clock. Behind-camera lateral values are
shifted by the sync offset (src/sync_views.py) and linearly interpolated onto side-camera times,
frame by frame. They are not smoothed over the whole clip here: a line through every frame
would also take in the frames after the ball hits the rim (a miss bouncing sideways), and
would give the early frames information from later in the flight. The noise of the per-frame
scale is averaged out later by the parabola fit, over the frames seen so far only.
"""

import numpy as np

from src.common.trajectory import Trajectory


def merge_side_and_behind(side_trajectory, behind_times, behind_lateral, offset_s):
    """
    side_trajectory : Trajectory from the side camera (lateral is NaN)
    behind_times    : behind-camera frame times (s, behind clock)
    behind_lateral  : lateral offsets (m) measured by the behind camera
    offset_s        : behind_time = side_time + offset_s (from sync_views.sync_offset)
    """
    times_on_side_clock = np.asarray(behind_times) - offset_s
    lateral = np.asarray(behind_lateral, dtype=float)
    finite = np.isfinite(lateral) & np.isfinite(times_on_side_clock)
    # The trajectory's t is "seconds since release"; convert back to the side clock.
    side_clock = side_trajectory.t + side_trajectory.meta.get("release_clock_s", 0.0)
    merged_lateral = np.full_like(side_trajectory.along, np.nan)
    if finite.sum() >= 2:
        merged_lateral = np.interp(side_clock, times_on_side_clock[finite], lateral[finite], left=np.nan, right=np.nan)
    meta = dict(side_trajectory.meta, merged_views=True, sync_offset_s=offset_s)
    return Trajectory(side_trajectory.t, side_trajectory.along, merged_lateral, side_trajectory.height,
                      side_trajectory.made, side_trajectory.shot_id, meta)
