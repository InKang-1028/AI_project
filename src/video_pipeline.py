"""
End-to-end processing of our own free-throw videos:

    side video --YOLO11--> ball pixels per frame --calibration--> meters
               --release detection--> Trajectory (common format)
    [behind video --YOLO11--> lateral offset --dribble/audio sync--> merged 3-D Trajectory]
    Trajectory --features + gradient boosting--> P(made) as a function of time
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.ball_detector import BallDetector, link_ball_track
from src.calibration import (
    behind_view_lateral,
    calibrate_side_view,
    gravity_check,
    scale_from_ball_size,
    scale_from_gravity,
)
from src.constants import RELEASE_HEIGHT_M, RIM_HEIGHT_M
from src.features import CLEAN_ENTRY_RADIUS_M, evaluate_ballistic, fit_ballistic, rim_crossing_time
from src.merge_views import merge_side_and_behind
from src.sync_views import sync_offset
from src.trajectory import Trajectory, entry_point, find_release_time

SECONDS_AFTER_RELEASE = 1.6
CONTACT_FREE_ALONG_M = 0.35


@dataclass
class VideoResult:
    trajectory: Trajectory
    ball_track: pd.DataFrame            # per-frame pixels (+ meters)
    calibration: object
    gravity: dict
    detection_rate: float               # share of flight frames with a ball
    probabilities: pd.DataFrame = field(default_factory=pd.DataFrame)
    actual_outcome: str = "unknown"     # from the observed rim crossing
    sync: dict = field(default_factory=dict)     # how the behind camera was time-aligned
    people: dict = field(default_factory=dict)   # frame time -> person boxes (display only)


def _trajectory_from_track(ball_track, calibration):
    """Convert pixels to meters, find the release and cut the flight window."""
    along, height = calibration.to_meters(ball_track["x_px"], ball_track["y_px"])
    ball_track["along_m"], ball_track["height_m"] = along, height

    detected = ball_track.dropna(subset=["height_m"])
    release_clock = find_release_time(detected["time_s"].to_numpy(), detected["height_m"].to_numpy())
    if release_clock is None:
        raise ValueError(f"no flight rising through {RELEASE_HEIGHT_M} m and above the rim was found; "
                         "check the rim click and the scale")

    window = ((ball_track["time_s"] >= release_clock - 0.3)
              & (ball_track["time_s"] <= release_clock + SECONDS_AFTER_RELEASE))
    flight = ball_track[window]
    trajectory = Trajectory(
        t=flight["time_s"].to_numpy() - release_clock,
        along=flight["along_m"].to_numpy(),
        lateral=np.full(len(flight), np.nan),
        height=flight["height_m"].to_numpy(),
        meta={"release_clock_s": float(release_clock)},
    )
    return trajectory, release_clock


def _contact_free_mask(trajectory):
    """Frames after release and before the ball can touch the rim."""
    flight_mask = trajectory.t >= 0
    near_rim = np.flatnonzero(flight_mask & (trajectory.along < CONTACT_FREE_ALONG_M))
    stop_time = trajectory.t[near_rim[0]] if len(near_rim) else np.inf
    return flight_mask & (trajectory.t < stop_time) & np.isfinite(trajectory.height)


def side_video_to_trajectory(video_path, rim_px, detector=None, meters_per_pixel=None, scale_mode="gravity",
                             region=None, progress=None):
    """
    Run the side-camera pipeline. Raises ValueError when no shot is found.

    scale_mode: "gravity" (default) - gravity as a ruler, refined after a first pass
                "ball"              - ball width only
                ignored when meters_per_pixel is given explicitly
    """
    detector = detector or BallDetector()
    candidates, frame_times, _, people = detector.detect_video(video_path, region=region, progress=progress)
    ball_track = link_ball_track(candidates, frame_times)
    if ball_track["x_px"].notna().sum() < 5:
        raise ValueError("the ball was detected in fewer than 5 frames")

    # --- Pass 1: scale from the ball size (or the user's value) ---------------
    calibration = calibrate_side_view(ball_track.dropna(), rim_px, meters_per_pixel)
    ball_size_scale = scale_from_ball_size(ball_track["w_px"], ball_track["h_px"])
    trajectory, release_clock = _trajectory_from_track(ball_track, calibration)

    # --- Pass 2: gravity as a ruler on the contact-free flight ----------------
    gravity_scale = np.nan
    flight = _contact_free_mask(trajectory)
    if flight.sum() >= 6:
        flight_clock = trajectory.t[flight] + release_clock
        flight_y = np.interp(flight_clock, ball_track["time_s"], ball_track["y_px"])
        gravity_scale = scale_from_gravity(flight_clock, flight_y)
    if meters_per_pixel is None and scale_mode == "gravity" and np.isfinite(gravity_scale):
        calibration.meters_per_pixel = gravity_scale
        trajectory, release_clock = _trajectory_from_track(ball_track, calibration)
        flight = _contact_free_mask(trajectory)
    trajectory.meta["source"] = str(video_path)

    # --- Checks -----------------------------------------------------------------
    # Gravity measured with the independent ball-size scale (the plan's "gravity check").
    clock = trajectory.t[flight] + release_clock
    y_px = np.interp(clock, ball_track["time_s"], ball_track["y_px"])
    gravity = gravity_check(trajectory.t[flight], RIM_HEIGHT_M + (rim_px[1] - y_px) * ball_size_scale)
    gravity.update(ball_size_scale=ball_size_scale, gravity_scale=float(gravity_scale),
                   used_scale=calibration.meters_per_pixel,
                   scale_agreement=float(ball_size_scale / gravity_scale) if np.isfinite(gravity_scale) else np.nan)

    flight_rows = ball_track[(ball_track["time_s"] >= release_clock)
                             & (ball_track["time_s"] <= release_clock + (trajectory.t[flight].max() if flight.any() else 0))]
    detection_rate = float(flight_rows["x_px"].notna().mean()) if len(flight_rows) else 0.0

    return VideoResult(trajectory=trajectory, ball_track=ball_track, calibration=calibration,
                       gravity=gravity, detection_rate=detection_rate,
                       actual_outcome=observed_outcome(trajectory),
                       people={round(float(time_s), 4): boxes for time_s, boxes in zip(frame_times, people)})


def add_behind_view(result, side_video, behind_video, rim_px_behind, detector=None, offset_s=None):
    """Merge lateral information from the behind camera into `result.trajectory`."""
    detector = detector or BallDetector()
    candidates, frame_times, _, _ = detector.detect_video(behind_video)
    behind_track = link_ball_track(candidates, frame_times)
    lateral = behind_view_lateral(behind_track["x_px"], np.minimum(behind_track["w_px"], behind_track["h_px"]),
                                  rim_px_behind[0])
    if offset_s is None:
        offset_s, result.sync = sync_offset(result.ball_track, behind_track, side_video, behind_video)
    else:
        result.sync = {"method": "given", "offset_s": offset_s}
    result.trajectory = merge_side_and_behind(result.trajectory, behind_track["time_s"].to_numpy(), lateral, offset_s)
    return result


def observed_outcome(trajectory):
    """
    Rough 'what actually happened' from the full observed flight: did the ball
    fall through rim height inside the rim? (Used for the on-screen check only;
    the real label comes from our label file.)
    """
    flight = trajectory.after_release()
    finite = np.isfinite(flight.height) & np.isfinite(flight.along)
    if finite.sum() < 3:
        return "unknown"
    lateral = flight.lateral[finite] if flight.has_lateral else np.zeros(finite.sum())
    crossing = entry_point(flight.t[finite], flight.along[finite], lateral, flight.height[finite])
    if crossing is None:
        return "unknown"
    return "made" if np.hypot(crossing[0], crossing[1]) < 0.23 else "missed"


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


def predicted_path(trajectory, obs_time, num_points=60):
    """Fitted parabola from frames seen up to obs_time, sampled until it passes the rim."""
    observed = trajectory.after_release(obs_time)
    finite = np.isfinite(observed.height) & np.isfinite(observed.along)
    if finite.sum() < 2:
        return None
    params, _ = fit_ballistic(observed.t[finite], observed.along[finite],
                              np.where(np.isfinite(observed.lateral[finite]), observed.lateral[finite], np.nan),
                              observed.height[finite])
    crossing_time = rim_crossing_time(params)
    end_time = crossing_time + 0.1 if np.isfinite(crossing_time) else 1.5
    times = np.linspace(0, min(end_time, 2.0), num_points)
    along, _, height = evaluate_ballistic(params, times)
    entry_along = params["along"][0] + params["along"][1] * crossing_time if np.isfinite(crossing_time) else np.nan
    return {"t": times, "along": along, "height": height, "entry_along": entry_along,
            "clean_entry": bool(np.isfinite(entry_along) and abs(entry_along) < CLEAN_ENTRY_RADIUS_M)}
