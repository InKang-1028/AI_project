"""
Common trajectory format shared by NBA tracking data and our own videos.

Every shot, whatever its source, becomes a `Trajectory`:
    t       seconds since release (release = ball rises through RELEASE_HEIGHT_M)
    along   horizontal distance still to travel to the rim center, meters
            (> 0 before the rim, 0 above the rim center, < 0 past it)
    lateral sideways offset from the shooter-to-rim line, meters, positive = the
            shooter's left (NaN when only a side camera is available)
    height  height above the floor, meters

The prediction model never knows where a trajectory came from.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.common.constants import RELEASE_HEIGHT_M, RIM_HEIGHT_M


@dataclass
class Trajectory:
    t: np.ndarray
    along: np.ndarray
    lateral: np.ndarray
    height: np.ndarray
    made: int = -1                  # 1 made, 0 missed, -1 unknown
    shot_id: str = ""
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def has_lateral(self):
        """True when the sideways axis was measured (3-D source)."""
        return bool(np.isfinite(self.lateral).any())

    def after_release(self, max_time=None):
        """Return a copy with only frames 0 <= t (<= max_time)."""
        keep = self.t >= 0
        if max_time is not None:
            keep &= self.t <= max_time + 1e-9
        return Trajectory(self.t[keep], self.along[keep], self.lateral[keep], self.height[keep],
                          self.made, self.shot_id, dict(self.meta))

    def to_frame(self):
        """Per-frame DataFrame (used for CSV export of our own shots)."""
        return pd.DataFrame({"t": self.t, "along": self.along, "lateral": self.lateral, "height": self.height})

    @staticmethod
    def from_frame(frame, made=-1, shot_id="", meta=None):
        lateral = frame["lateral"].to_numpy() if "lateral" in frame else np.full(len(frame), np.nan)
        return Trajectory(frame["t"].to_numpy(), frame["along"].to_numpy(), lateral,
                          frame["height"].to_numpy(), made, shot_id, meta or {})


# ---------------------------------------------------------------------------
# Release detection
# ---------------------------------------------------------------------------
def find_release_time(times, heights, release_height=RELEASE_HEIGHT_M, min_apex=RIM_HEIGHT_M + 0.3):
    """
    Return the (interpolated) time when the ball first rises through
    `release_height` on a flight that then climbs above `min_apex`.
    Returns None when no such flight exists.
    """
    for index in range(1, len(heights)):
        if heights[index - 1] < release_height <= heights[index]:
            # The flight must continue to rise above the rim.
            following = heights[index:]
            below = np.flatnonzero(following < release_height - 0.3)
            flight_end = below[0] if len(below) else len(following)
            if np.nanmax(following[:flight_end]) >= min_apex:
                fraction = (release_height - heights[index - 1]) / (heights[index] - heights[index - 1])
                return times[index - 1] + fraction * (times[index] - times[index - 1])
    return None


# ---------------------------------------------------------------------------
# Rim-plane crossing (shared by the oracle, the physics rule and the app)
# ---------------------------------------------------------------------------
def entry_point(times, along, lateral, height, rim_height=RIM_HEIGHT_M):
    """
    First time the trajectory falls through rim height after its apex.
    Returns (along, lateral, time) interpolated at that moment, or None.
    """
    if len(height) < 2:
        return None
    apex_index = int(np.nanargmax(height))
    for index in range(max(apex_index, 1), len(height)):
        if height[index - 1] >= rim_height > height[index]:
            fraction = (height[index - 1] - rim_height) / (height[index - 1] - height[index])

            def interpolate(values):
                return values[index - 1] + fraction * (values[index] - values[index - 1])

            return interpolate(along), interpolate(lateral), interpolate(times)
    return None


# ---------------------------------------------------------------------------
# Table I/O for many trajectories
# ---------------------------------------------------------------------------
SHOT_COLUMNS = ["shot_id", "made"]


def trajectories_to_tables(trajectories):
    """List[Trajectory] -> (shots DataFrame, frames DataFrame)."""
    shot_rows, frame_tables = [], []
    for trajectory in trajectories:
        shot_rows.append({"shot_id": trajectory.shot_id, "made": trajectory.made, **trajectory.meta})
        frame = trajectory.to_frame()
        frame.insert(0, "shot_id", trajectory.shot_id)
        frame_tables.append(frame)
    return pd.DataFrame(shot_rows), pd.concat(frame_tables, ignore_index=True)


def tables_to_trajectories(shots_table, frames_table):
    """Inverse of `trajectories_to_tables`."""
    frames_by_shot = dict(tuple(frames_table.groupby("shot_id", sort=False)))
    trajectories = []
    for row in shots_table.to_dict("records"):
        shot_id, made = row.pop("shot_id"), row.pop("made")
        trajectories.append(Trajectory.from_frame(frames_by_shot[shot_id], made=int(made), shot_id=shot_id, meta=row))
    return trajectories
