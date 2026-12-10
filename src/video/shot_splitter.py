"""
Split a whole recording session (one long video per camera) into one clip per
shot, named the way src/video/session.py expects:

    clips/shot01_side.mp4   clips/shot01_behind.mp4   clips/splits.csv

    long side video   --YOLO11 (every n-th frame)--> ball above the rim line --> shot times
    long behind video --same--> shot times --pair with the side shots + audio--> session offset
    shot times --ffmpeg--> clips (a few seconds before the shot to keep the dribble used for sync)

Finding the shots needs no calibration: during a free throw the ball is only
higher than the rim while it is in flight (the release point is below the rim),
so a shot is a run of frames where a ball is detected above the rim's pixel row.
Runs closer than MERGE_GAP_S belong to the same shot (the ball can bounce up
off the rim). Runs whose "ball" is far larger than the session's usual ball
(a hand in front of the phone at start / stop) are dropped.

The two phones start recording at different moments. The session offset
(behind_time = side_time + offset) comes from pairing the shot times of both
views; the audio of the whole recordings is the guide for which shot pairs
with which and, when it agrees, the more precise value. The cut is only a
rough alignment: inside each clip pair the usual dribble-bounce sync
(src/sync_views.py) refines it.

Phones often record with a variable frame rate, and the two cameras often
differ in frame rate (e.g. 60 fps original vs. a 30 fps copy compressed by a
messenger app): all times here are video timestamps, never frame counts, and
the clips keep the original timestamps (no frame-rate conversion).
"""

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import soundfile
from scipy.signal import correlate

from src.common.video_io import open_video
from src.video.sync_views import ENVELOPE_RATE, SAMPLE_RATE, ffmpeg_executable, loudness_envelope, offset_from_bounces

FRAME_STEP = 2                  # YOLO on every 2nd frame: a flight above the rim lasts ~0.5-1 s
ABOVE_RIM_MARGIN_PX = 0.0       # ball center this far above the rim's pixel row counts as "above"
MAX_GAP_S = 0.4                 # missed detections inside one run of "above the rim" frames
MIN_DETECTIONS = 3              # a run needs this many detections (rejects a single false positive)
MAX_SIZE_RATIO = 1.5            # a shot whose ball is this much larger / smaller than usual is not our ball
MERGE_GAP_S = 1.5               # runs closer than this are one shot (bounce off the rim)
SECONDS_BEFORE = 4.0            # clip start before the ball first passes the rim line (dribble + release)
SECONDS_AFTER = 2.5             # clip end after the ball last was above the rim line
GAP_TO_PREVIOUS_S = 0.5         # a clip never starts before the previous shot is over (+ this)
PAIR_TOLERANCE_S = 0.35         # side / behind shot times this close (after shifting) are the same shot
MAX_AUDIO_SHIFT_S = 600.0       # the phones were started at most this far apart
RIM_SAMPLE_OFFSETS_S = (-3.0, -2.0, -1.0, 0.0, 2.0)   # around the shot time: where to look for the rim
AUDIO_AGREEMENT_S = 0.25        # use the audio offset when it is this close to the shot-pairing offset
BAND_ABOVE = 0.35               # scanned band: this share of the frame height above the rim row ...
BAND_BELOW = 0.10               # ... and this share below it (a crop makes a far, small ball larger for YOLO)


@dataclass
class ShotEvent:
    start_s: float              # first time the ball is seen above the rim line
    end_s: float                # last time
    detections: int
    width_px: float = np.nan    # median width of those detections


# ---------------------------------------------------------------------------
# Shots in one long video
# ---------------------------------------------------------------------------
def above_rim_detections(candidates_per_frame, frame_times, rim_y_px, margin_px=ABOVE_RIM_MARGIN_PX):
    """(times, widths) of the frames where a detected ball is higher (smaller y) than the rim row
    (the widest such detection if there are several)."""
    rows = []
    for candidates, time_s in zip(candidates_per_frame, frame_times):
        above = [candidate.width for candidate in candidates if candidate.center_y < rim_y_px - margin_px]
        if above:
            rows.append((time_s, max(above)))
    rows = np.array(rows, dtype=float).reshape(-1, 2)
    return rows[:, 0], rows[:, 1]


def group_shot_events(times, widths=None, max_gap_s=MAX_GAP_S, min_detections=MIN_DETECTIONS,
                      merge_gap_s=MERGE_GAP_S):
    """Above-the-rim frame times (+ ball widths) -> list of ShotEvent (runs of frames, then nearby runs merged)."""
    times = np.asarray(times, dtype=float)
    widths = np.full(len(times), np.nan) if widths is None else np.asarray(widths, dtype=float)
    order = np.argsort(times)
    times, widths = times[order], widths[order]
    if len(times) == 0:
        return []
    breaks = np.flatnonzero(np.diff(times) > max_gap_s) + 1
    runs = [(run, run_widths) for run, run_widths in zip(np.split(times, breaks), np.split(widths, breaks))
            if len(run) >= min_detections]

    events, event_widths = [], []
    for run, run_widths in runs:
        if events and run[0] - events[-1].end_s <= merge_gap_s:
            events[-1].end_s = float(run[-1])
            events[-1].detections += len(run)
            event_widths[-1] = np.concatenate([event_widths[-1], run_widths])
        else:
            events.append(ShotEvent(float(run[0]), float(run[-1]), len(run)))
            event_widths.append(run_widths)
    for event, values in zip(events, event_widths):
        event.width_px = float(np.median(values)) if np.isfinite(values).any() else np.nan
    return events


def drop_size_outliers(events, max_ratio=MAX_SIZE_RATIO):
    """
    With a fixed camera the ball has about the same size in every shot. Something
    else taken for a ball - typically a hand or a head right in front of the
    phone while starting or stopping the recording - is much larger (or a far
    object much smaller). Events whose median width is more than max_ratio away
    from the session median are dropped.
    """
    widths = np.array([event.width_px for event in events])
    if len(events) < 3 or not np.isfinite(widths).any():
        return events
    typical = np.nanmedian(widths)
    return [event for event in events
            if not np.isfinite(event.width_px) or 1 / max_ratio <= event.width_px / typical <= max_ratio]


def rim_band(video_path, rim_y_px, above=BAND_ABOVE, below=BAND_BELOW):
    """(x0, y0, x1, y1): full width, a horizontal band around the rim row (upright frame as decoded)."""
    capture = open_video(video_path)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise FileNotFoundError(f"cannot read video: {video_path}")
    height, width = frame.shape[:2]
    return (0, int(max(rim_y_px - above * height, 0)), width, int(min(rim_y_px + below * height, height)))


def detect_shot_events(video_path, rim_px, detector=None, frame_step=FRAME_STEP, start_s=0.0, end_s=None,
                       progress=None, return_times=False):
    """
    Run YOLO over a whole session video (a band around the rim row only) ->
    list of ShotEvent (times on that video's clock). return_times=True also returns
    the raw above-the-rim frame times.
    """
    from src.video.ball_detector import BallDetector

    detector = detector or BallDetector()
    candidates, frame_times, _ = detector.detect_video(video_path, region=rim_band(video_path, rim_px[1]),
                                                          start_time=start_s, end_time=end_s,
                                                          progress=progress, frame_step=frame_step)
    times, widths = above_rim_detections(candidates, frame_times, rim_px[1])
    events = drop_size_outliers(group_shot_events(times, widths))
    return (events, times) if return_times else events


# ---------------------------------------------------------------------------
# Session offset between the two cameras
# ---------------------------------------------------------------------------
def load_full_audio(video_path):
    """Mono audio of a whole video (float32, SAMPLE_RATE)."""
    with tempfile.TemporaryDirectory() as temporary_dir:
        wav_path = Path(temporary_dir) / "audio.wav"
        command = [ffmpeg_executable(), "-y", "-loglevel", "error", "-i", str(video_path),
                   "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), str(wav_path)]
        subprocess.run(command, check=True)
        audio, _ = soundfile.read(wav_path, dtype="float32")
    return audio


def audio_session_offset(side_video, behind_video, max_shift_s=MAX_AUDIO_SHIFT_S):
    """behind_time = side_time + offset, from the onset envelopes of the whole recordings (FFT correlation)."""
    side_envelope = loudness_envelope(load_full_audio(side_video))
    behind_envelope = loudness_envelope(load_full_audio(behind_video))
    correlation = correlate(behind_envelope, side_envelope, mode="full", method="fft")
    lags = np.arange(-len(side_envelope) + 1, len(behind_envelope))
    allowed = np.abs(lags) <= max_shift_s * ENVELOPE_RATE
    return float(lags[allowed][np.argmax(correlation[allowed])] / ENVELOPE_RATE)


def session_offset(side_events, behind_events, side_video=None, behind_video=None):
    """
    behind_time = side_time + offset for the whole session.
    Returns (offset_s, info dict). Shot pairing decides; the audio guides the pairing
    and replaces the value when both agree (the audio has ms resolution, the
    "first frame above the rim" of two views only ~1/fps and a bit of perspective).
    """
    audio_offset = np.nan
    if side_video is not None and behind_video is not None:
        try:
            audio_offset = audio_session_offset(side_video, behind_video)
        except (subprocess.CalledProcessError, RuntimeError, ValueError):
            audio_offset = np.nan

    side_times = [event.start_s for event in side_events]
    behind_times = [event.start_s for event in behind_events]
    shots_offset, pairs = offset_from_bounces(side_times, behind_times, tolerance_s=PAIR_TOLERANCE_S,
                                              near=audio_offset, near_window_s=PAIR_TOLERANCE_S)
    if not np.isfinite(shots_offset):
        shots_offset, pairs = offset_from_bounces(side_times, behind_times, tolerance_s=PAIR_TOLERANCE_S)

    info = {"audio_offset_s": audio_offset, "shots_offset_s": shots_offset, "paired_shots": pairs,
            "side_shots": len(side_times), "behind_shots": len(behind_times)}
    if np.isfinite(shots_offset):
        audio_agrees = np.isfinite(audio_offset) and abs(audio_offset - shots_offset) <= AUDIO_AGREEMENT_S
        info["method"] = "shots + audio" if audio_agrees else "shots"
        return (audio_offset if audio_agrees else shots_offset), info
    if np.isfinite(audio_offset):
        info["method"] = "audio"
        return audio_offset, info
    raise ValueError("cannot align the two videos: no shot seen in both and no usable audio")


# ---------------------------------------------------------------------------
# Cutting
# ---------------------------------------------------------------------------
def clip_windows(events, seconds_before=SECONDS_BEFORE, seconds_after=SECONDS_AFTER, gap_s=GAP_TO_PREVIOUS_S):
    """(start, end) per shot on the side clock; a clip never reaches back into the previous shot."""
    windows = []
    for index, event in enumerate(events):
        start = max(event.start_s - seconds_before, 0.0)
        if index > 0:
            start = max(start, events[index - 1].end_s + gap_s)
        windows.append((start, event.end_s + seconds_after))
    return windows


def cut_clip(video_path, start_s, end_s, output_path, crf=17):
    """
    Frame-accurate cut (re-encoded H.264, so the first frame is not bound to a key
    frame). Timestamps are passed through unchanged: no frame is duplicated or
    dropped to reach a constant frame rate. The phone's rotation flag is applied,
    so the clip shows the same upright picture (and pixel coordinates) as the original.
    """
    start_s = max(start_s, 0.0)
    command = [ffmpeg_executable(), "-y", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-i", str(video_path),
               "-t", f"{end_s - start_s:.3f}", "-map", "0:v:0", "-map", "0:a:0?",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
               "-fps_mode", "passthrough", "-c:a", "aac", "-b:a", "128k", str(output_path)]
    subprocess.run(command, check=True)


def split_session(side_video, output_dir, rim_side, behind_video=None, rim_behind=None, detector=None,
                  offset_s=None, shot_times=None, start_s=0.0, end_s=None, paired_only=False, first_index=1,
                  log=print):
    """
    Cut a session into shotNN_side.mp4 + shotNN_behind.mp4 (or shotNN.mp4 when only the
    side camera has the shot) and write splits.csv (+ sync.json).

    shot_times: optional list of side-clock times (s) of the shots, to skip the detection
                (each is used as the moment the ball passes the rim line)
    offset_s  : optional known behind_time - side_time; otherwise measured
    start_s, end_s: only shots in this part of the side video (e.g. skip the camera set-up)
    paired_only: skip the shots the behind camera did not see (no side-only clips)
    Returns the splits table (DataFrame).
    """
    from src.video.ball_detector import BallDetector

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detector = detector or BallDetector()

    if shot_times is not None:
        side_events = [ShotEvent(float(time_s), float(time_s) + 1.0, 0) for time_s in sorted(shot_times)
                       if time_s >= start_s and (end_s is None or time_s <= end_s)]
        log(f"  side: {len(side_events)} shot times given")
    else:
        log(f"  side: scanning {Path(side_video).name}")
        side_events = detect_shot_events(side_video, rim_side, detector, start_s=start_s, end_s=end_s)
        log(f"  side: {len(side_events)} shots found")
    if not side_events:
        raise ValueError("no shot found in the side video; check --rim-side (the rim's pixel row) "
                         "or give the shot times")

    sync, behind_events = {}, None
    if behind_video is not None and offset_s is None:
        behind_events = []
        if rim_behind is not None:
            log(f"  behind: scanning {Path(behind_video).name}")
            behind_events = detect_shot_events(behind_video, rim_behind, detector)
            log(f"  behind: {len(behind_events)} shots found")
        offset_s, sync = session_offset(side_events, behind_events, side_video, behind_video)
        log(f"  offset behind - side: {offset_s:+.3f} s ({sync['method']}; audio {sync['audio_offset_s']:+.3f} s, "
            f"shots {sync['shots_offset_s']:+.3f} s from {sync['paired_shots']} pairs)")
        behind_events = behind_events or None              # no scan: decide by the recording span only
    behind_duration = video_duration(behind_video) if behind_video is not None else 0.0

    rows, number = [], first_index - 1
    for event, (start, end) in zip(side_events, clip_windows(side_events)):
        reason = None
        if behind_video is not None:
            reason = behind_problem(event, start + offset_s, end + offset_s, offset_s, behind_duration, behind_events)
        if paired_only and reason:
            log(f"  skipped {start:7.2f} - {end:7.2f} s ({reason})")
            continue
        number += 1
        name = f"shot{number:02d}"
        row = {"clip": name, "side_start_s": round(start, 3), "side_end_s": round(end, 3),
               "shot_time_s": round(event.start_s, 3), "detections": event.detections}
        if behind_video is not None and reason is None:
            cut_clip(side_video, start, end, output_dir / f"{name}_side.mp4")
            cut_clip(behind_video, start + offset_s, end + offset_s, output_dir / f"{name}_behind.mp4")
            row["behind_start_s"] = round(start + offset_s, 3)
        else:
            cut_clip(side_video, start, end, output_dir / f"{name}.mp4")
        row["views"] = "side" if behind_video is None or reason else "side+behind"
        rows.append(row)
        log(f"  {name}: {start:7.2f} - {end:7.2f} s  {row['views']}" + (f" ({reason})" if reason else ""))

    rim_side, side_rim_width = refine_rim(side_video, rim_side, side_events, log, "side")
    behind_rim_width = None
    if behind_video is not None and rim_behind is not None:
        rim_behind, behind_rim_width = refine_rim(behind_video, rim_behind, behind_events, log, "behind")
    table = add_rim_columns(pd.DataFrame(rows), side_video, rim_side, behind_video, rim_behind, offset_s, log)
    # The rim ellipse's width: a ruler of known size (used for the behind camera's left/right scale).
    table["rim_side_width_px"] = side_rim_width
    if behind_video is not None:
        table["rim_behind_width_px"] = behind_rim_width
    table.to_csv(output_dir / "splits.csv", index=False)
    if sync or offset_s is not None:
        info = dict(sync, offset_s=offset_s, side_video=str(side_video), behind_video=str(behind_video),
                    rim_side=list(rim_side), rim_behind=list(rim_behind) if rim_behind is not None else None,
                    rim_side_width_px=side_rim_width, rim_behind_width_px=behind_rim_width)
        (output_dir / "sync.json").write_text(json.dumps(info, indent=2, default=float))
    return table


def refine_rim(video, rim_px, events, log=print, view=""):
    """
    Clicked rim -> (center of the rim ellipse, rim width in px or None) (src/rim_tracker.py);
    needs the ball size seen in the scan.
    """
    from src.video.rim_tracker import refine_rim_center

    widths = [event.width_px for event in events or [] if np.isfinite(event.width_px)]
    if not widths:
        return tuple(rim_px), None
    x, y, rim_width = refine_rim_center(video, rim_px, float(np.median(widths)), log=log, view=view)
    return (x, y), rim_width


def add_rim_columns(table, side_video, rim_side, behind_video=None, rim_behind=None, offset_s=None, log=print):
    """
    Per clip, the rim position around the shot (src/rim_tracker.py: the camera may
    have sagged or been moved since the frame the rim was read from). src/video/session.py
    uses these columns instead of the single --rim-side / --rim-behind. A match that
    is not trusted keeps the given position.
    """
    from src.video.rim_tracker import rim_positions

    table = table.copy()
    # Several moments of each clip (the ball or the shooter can hide the rim at the shot itself).
    moments = np.array(RIM_SAMPLE_OFFSETS_S)
    side_times = table["shot_time_s"].to_numpy()
    views = [("side", side_video, rim_side, side_times)]
    if behind_video is not None and rim_behind is not None and "behind_start_s" in table:
        has_behind = table["behind_start_s"].notna().to_numpy()
        views.append(("behind", behind_video, rim_behind, np.where(has_behind, side_times + offset_s, np.nan)))
    for view, video, rim_px, times in views:
        xs, ys, scores = [], [], []
        valid = np.isfinite(times)
        matches = iter(rim_positions(video, rim_px, [time_s + moments for time_s in times[valid]]))
        for is_valid in valid:
            match = next(matches) if is_valid else None
            if match is None or not match.trusted:
                xs.append(rim_px[0] if match else np.nan)
                ys.append(rim_px[1] if match else np.nan)
            else:
                xs.append(round(match.x, 1))
                ys.append(round(match.y, 1))
            scores.append(round(match.score, 3) if match else np.nan)
        table[f"rim_{view}_x"], table[f"rim_{view}_y"], table[f"rim_{view}_score"] = xs, ys, scores
        moved = np.hypot(np.array(xs) - rim_px[0], np.array(ys) - rim_px[1])
        if np.nanmax(moved, initial=0) > 3:
            log(f"  {view} rim moved up to {np.nanmax(moved):.0f} px during the session (tracked per clip)")
    return table


def video_duration(video_path):
    capture = open_video(video_path)
    frames, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return frames / fps if fps else 0.0


def behind_problem(event, behind_start, behind_end, offset_s, behind_duration, behind_events):
    """Why this shot gets no behind clip (None: it gets one)."""
    if behind_start < 0:
        return "behind camera not recording yet"
    if behind_end > behind_duration:
        return "behind camera already stopped"
    if behind_events is not None:
        expected = event.start_s + offset_s
        if not any(abs(other.start_s - expected) <= PAIR_TOLERANCE_S for other in behind_events):
            return "shot not seen by the behind camera (moved?)"
    return None
