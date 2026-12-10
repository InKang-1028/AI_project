"""
Make an NBA tracking trajectory look like one measured from our two phone
videos, so the classifier can be trained (and tested) on video-like input
while keeping the real NBA made / missed labels (the video-trained classifier).

Error sources (default sizes from our own measurements, see docs):
    frame rate        phone 30 or 60 fps instead of SportVU 25 fps
    missed frames     YOLO misses some frames (fine-tuned model: ~3 % in flight)
    release time      t = 0 is found by interpolating the 2.6 m crossing on noisy points
    side camera       per-frame position error (YOLO center ~2 px -> ~1.5 cm),
                      scale error of the gravity ruler (1-4 %),
                      rim click error (a constant shift of the whole shot)
    behind camera     left/right from the ball width: larger scale error and
                      per-frame noise, plus the time-sync error of the two videos
    side only (2-D)   lateral = NaN (handled by the 2-D model)

All sizes are standard deviations; one random draw per shot (scale, shift)
or per frame (position noise).
"""

from dataclasses import dataclass

import numpy as np

from src.common.constants import RIM_HEIGHT_M, SEED
from src.common.trajectory import Trajectory


@dataclass
class VideoNoise:
    fps_choices: tuple = (30.0, 60.0)
    miss_rate: float = 0.05
    release_time_sd_s: float = 0.008
    side_position_sd_m: float = 0.015
    side_scale_sd: float = 0.03
    rim_click_sd_m: float = 0.02
    behind_position_sd_m: float = 0.04
    behind_scale_sd: float = 0.10
    sync_sd_s: float = 0.010


def degrade(trajectory, rng, noise=VideoNoise()):
    """One video-like copy of `trajectory` (same label and id)."""
    fps = float(rng.choice(noise.fps_choices))
    start = trajectory.t[0] + rng.uniform(0, 1 / fps)
    times = np.arange(start, trajectory.t[-1], 1 / fps)
    keep = rng.random(len(times)) >= noise.miss_rate
    times = times[keep]

    def resample(values, at):
        finite = np.isfinite(values)
        if finite.sum() < 2:
            return np.full(len(at), np.nan)
        return np.interp(at, trajectory.t[finite], values[finite], left=np.nan, right=np.nan)

    # Side camera: along + height, scaled about the rim (the calibration's origin) and shifted.
    scale = 1.0 + rng.normal(0, noise.side_scale_sd)
    shift_along, shift_height = rng.normal(0, noise.rim_click_sd_m, size=2)
    along = resample(trajectory.along, times) * scale + shift_along
    height = RIM_HEIGHT_M + (resample(trajectory.height, times) - RIM_HEIGHT_M) * scale + shift_height
    along += rng.normal(0, noise.side_position_sd_m, len(times))
    height += rng.normal(0, noise.side_position_sd_m, len(times))

    # Behind camera: lateral at slightly wrong times (sync), own scale and noise.
    if trajectory.has_lateral:
        sync_error = rng.normal(0, noise.sync_sd_s)
        lateral = resample(trajectory.lateral, times + sync_error) * (1.0 + rng.normal(0, noise.behind_scale_sd))
        lateral += rng.normal(0, noise.behind_position_sd_m, len(times))
    else:
        lateral = np.full(len(times), np.nan)

    # The release is found again on the noisy points -> small error of t = 0.
    times = times + rng.normal(0, noise.release_time_sd_s)
    valid = np.isfinite(along) & np.isfinite(height)
    return Trajectory(times[valid], along[valid], lateral[valid], height[valid],
                      trajectory.made, trajectory.shot_id, dict(trajectory.meta, video_like=True, fps=fps))


def degrade_all(trajectories, seed=SEED, copies=1, noise=VideoNoise()):
    """`copies` video-like versions of every trajectory (ids get a suffix when copies > 1)."""
    rng = np.random.default_rng(seed)
    result = []
    for trajectory in trajectories:
        for copy in range(copies):
            degraded = degrade(trajectory, rng, noise)
            if copies > 1:
                degraded.meta["copy"] = copy
            result.append(degraded)
    return result
