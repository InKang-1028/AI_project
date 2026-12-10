"""
A folder of shot clips (one shot per clip, made by src/video/shot_splitter.py) -> trajectories.

    <name>_side.mp4 (+ <name>_behind.mp4)   two cameras: only clips both cameras saw are kept
    <name>.mp4                               side camera only
    splits.csv                               rim position per clip (camera drift), optional
    outcomes.csv (clip,made)                 real results, optional
"""

import numpy as np
import pandas as pd

from src.video.ball_detector import BallDetector
from src.video.calibration import ball_box_scale, boxes_at_rim_distance
from src.video.clip_analysis import add_behind_view, behind_track, side_video_to_trajectory
from src.video.shot_splitter import rim_band

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi"}


def clips_in(folder, keep_unpaired=False):
    """
    {clip name: (side video, behind video or None)}.
    A two-camera session (any *_behind clip) keeps only the clips both cameras have:
    a side-only or behind-only clip is left out (reported), unless keep_unpaired.
    A side-only session (no *_behind clip at all) keeps every clip.
    """
    videos = sorted(path for path in folder.iterdir() if path.suffix.lower() in VIDEO_SUFFIXES)
    behind = {path.stem[: -len("_behind")]: path for path in videos if path.stem.endswith("_behind")}
    clips = {}
    for path in videos:
        if path.stem.endswith("_behind"):
            continue
        name = path.stem[: -len("_side")] if path.stem.endswith("_side") else path.stem
        clips[name] = (path, behind.get(name))
    if behind and not keep_unpaired:
        unpaired = sorted([name for name, (_, other) in clips.items() if other is None]
                          + [name for name in behind if name not in clips])
        if unpaired:
            print(f"  left out (not seen by both cameras): {', '.join(unpaired)}")
        clips = {name: pair for name, pair in clips.items() if pair[1] is not None}
    return clips


def per_clip_rims(folder):
    """{clip: {"side": (x, y), "behind": (x, y)}} from the rim columns of splits.csv (written by the split step)."""
    path = folder / "splits.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    rims = {}
    for view in ("side", "behind"):
        if f"rim_{view}_x" not in table:
            continue
        for row in table.itertuples():
            x, y = getattr(row, f"rim_{view}_x"), getattr(row, f"rim_{view}_y")
            if np.isfinite(x) and np.isfinite(y):
                rims.setdefault(str(row.clip), {})[view] = (float(x), float(y))
            width = getattr(row, f"rim_{view}_width_px", np.nan)
            if np.isfinite(width):
                rims.setdefault(str(row.clip), {})[f"{view}_width"] = float(width)
    if rims:
        print(f"  rim position per clip from {path.name} (camera drift tracked)")
    return rims


def session_box_scale(clips, rims, rim_behind, detector):
    """
    Behind camera: how much larger the YOLO box is than the ball, with the rim
    (45.7 cm, width from the split step) as the ruler, over all clips of the session.
    1.0 (no correction) without rim widths.
    """
    ratios = []
    for name, (_, behind_video) in clips.items():
        width = rims.get(name, {}).get("behind_width")
        rim = rims.get(name, {}).get("behind", rim_behind)
        if behind_video is None or width is None or rim is None:
            continue
        track = behind_track(behind_video, detector)
        ratios.extend(boxes_at_rim_distance(track["y_px"], np.minimum(track["w_px"], track["h_px"]), rim[1], width))
    scale = ball_box_scale(ratios)
    if ratios:
        print(f"  behind ball box / true ball size: {scale:.2f} (rim as the ruler, {len(ratios)} boxes)")
    return scale


def trajectories_from_videos(folder, rim_side, rim_behind, trajectory_dir, side_band=False, keep_unpaired=False,
                             detector=None, frame_step_side=1):
    """
    Every shot clip of a folder -> one Trajectory each (also saved as trajectory_dir/<clip>.csv).
    made = outcomes.csv (clip,made) if given, else the outcome seen in the video (1 / 0, -1 unknown).
    """
    outcomes = {}
    if (folder / "outcomes.csv").exists():
        table = pd.read_csv(folder / "outcomes.csv")
        outcomes = dict(zip(table["clip"].astype(str), table["made"].astype(int)))

    rims = per_clip_rims(folder)
    detector = detector or BallDetector()
    clips = clips_in(folder, keep_unpaired)
    box_scale = session_box_scale(clips, rims, rim_behind, detector)
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    trajectories = []
    for name, (side_video, behind_video) in clips.items():
        print(f"  {name}: {side_video.name}" + (f" + {behind_video.name}" if behind_video else ""))
        clip_rim_side = rims.get(name, {}).get("side", rim_side)
        clip_rim_behind = rims.get(name, {}).get("behind", rim_behind)
        try:
            region = rim_band(side_video, clip_rim_side[1]) if side_band else None
            result = side_video_to_trajectory(side_video, clip_rim_side, detector, region=region,
                                              frame_step=frame_step_side)
            if behind_video is not None and clip_rim_behind is not None:
                add_behind_view(result, side_video, behind_video, clip_rim_behind, detector, box_scale=box_scale)
        except ValueError as error:
            print(f"    skipped: {error}")
            continue
        trajectory = result.trajectory
        trajectory.shot_id = name
        seen = {"made": 1, "missed": 0}.get(result.actual_outcome, -1)
        trajectory.made = outcomes.get(name, seen)
        trajectory.to_frame().assign(made=trajectory.made).to_csv(trajectory_dir / f"{name}.csv", index=False)
        trajectories.append(trajectory)
    return trajectories
