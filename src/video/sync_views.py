"""
Synchronize the side and behind phone videos (their recordings start at
different moments, so the same instant has different times in the two files).

Primary: a dribble before the shot. The moment the ball hits the floor is a
sharp event that both cameras see: the vertical image velocity flips sign.
Each bounce time is found with sub-frame precision (a short curve is fitted
to the falling and to the rising frames, the bounce is where they meet), and
the bounces of the two videos are paired to get the time shift.

Fallback / cross-check: the audio. Both tracks are extracted with ffmpeg,
turned into an onset envelope (sharp sounds such as the bounce or a clap) and
the shift that best aligns the two envelopes is used.

    behind_time = side_time + offset_s
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile

SAMPLE_RATE = 16000
ENVELOPE_RATE = 1000            # 1 ms resolution
SEARCH_SECONDS = 15.0           # audio: the sync sound must happen in the first seconds


def ffmpeg_executable():
    """System ffmpeg, or the one shipped with the imageio-ffmpeg pip package."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def load_audio(video_path, max_seconds=SEARCH_SECONDS):
    """Mono audio of the first `max_seconds` of a video as float32 array."""
    with tempfile.TemporaryDirectory() as temporary_dir:
        wav_path = Path(temporary_dir) / "audio.wav"
        command = [ffmpeg_executable(), "-y", "-loglevel", "error", "-i", str(video_path), "-t", str(max_seconds),
                   "-ac", "1", "-ar", str(SAMPLE_RATE), str(wav_path)]
        subprocess.run(command, check=True)
        audio, _ = soundfile.read(wav_path, dtype="float32")
    return audio


def loudness_envelope(audio):
    """Rectified, down-sampled onset envelope (emphasizes sharp sounds like a clap)."""
    window = SAMPLE_RATE // ENVELOPE_RATE
    usable = len(audio) // window * window
    energy = np.abs(audio[:usable]).reshape(-1, window).max(axis=1)
    onset = np.maximum(np.diff(energy, prepend=energy[0]), 0.0)
    return onset / (onset.max() + 1e-9)


def find_offset(side_video, behind_video, max_shift_s=5.0):
    """Seconds to add to side-camera times to get behind-camera times."""
    side_envelope = loudness_envelope(load_audio(side_video))
    behind_envelope = loudness_envelope(load_audio(behind_video))
    correlation = np.correlate(behind_envelope, side_envelope, mode="full")
    lags = np.arange(-len(side_envelope) + 1, len(behind_envelope))
    allowed = np.abs(lags) <= max_shift_s * ENVELOPE_RATE
    best_lag = lags[allowed][np.argmax(correlation[allowed])]
    return best_lag / ENVELOPE_RATE


def clap_time(video_path):
    """Time (s) of the loudest sharp sound -> useful to check a bounce / clap manually."""
    envelope = loudness_envelope(load_audio(video_path))
    return float(np.argmax(envelope) / ENVELOPE_RATE)


# ---------------------------------------------------------------------------
# Visual sync: floor bounces of a dribble
# ---------------------------------------------------------------------------
BOUNCE_WINDOW_S = 0.17             # frames this close before / after the bounce are fitted
MIN_TRAVEL_DIAMETERS = 1.0         # the ball must fall and rise at least this much inside the window
MIN_FRAMES_PER_SIDE = 3
BOUNCE_MATCH_TOLERANCE_S = 0.04    # bounces of the two views closer than this (after shifting) are a pair


def _fit_bounce(times, y_px, around, previous, following):
    """
    Physics fit around one bounce: the same gravity curvature on both sides,
    a common floor position, and the vertical velocity flips at the bounce:
        y(t) = floor + c (t - tb)^2 + v_down (t - tb)   for t <  tb
        y(t) = floor + c (t - tb)^2 + v_up   (t - tb)   for t >= tb
    Linear in (floor, c, v_down, v_up) for a fixed tb, so tb is found by a fine
    grid search between the neighbouring frames. Returns (tb, residual).
    """
    best = (float(times[around]), np.inf)
    for bounce in np.linspace(previous, following, 121):
        offset = times - bounce
        before = offset < 0
        design = np.column_stack([np.ones_like(offset), offset ** 2, offset * before, offset * ~before])
        coefficients, *_ = np.linalg.lstsq(design, y_px, rcond=None)
        residual = float(np.sum((design @ coefficients - y_px) ** 2))
        if residual < best[1]:
            best = (float(bounce), residual)
    return best


def bounce_times(times, y_px, ball_width_px):
    """
    Floor-bounce times (s) in one ball track. Image y grows downward, so a
    bounce is a local maximum of y where the ball fell, and then rose, by at
    least MIN_TRAVEL_DIAMETERS within BOUNCE_WINDOW_S (this rejects noise on a
    ball that is held still). Missed frames (NaN) are skipped.
    """
    times = np.asarray(times, dtype=float)
    y_px = np.asarray(y_px, dtype=float)
    width = np.asarray(ball_width_px, dtype=float)
    valid = np.isfinite(times) & np.isfinite(y_px)
    times, y_px, width = times[valid], y_px[valid], width[valid]
    if len(times) < 2 * MIN_FRAMES_PER_SIDE + 1:
        return np.array([])
    min_travel = MIN_TRAVEL_DIAMETERS * float(np.nanmedian(width))

    bounces = []
    for index in range(1, len(times) - 1):
        window = np.abs(times - times[index]) <= BOUNCE_WINDOW_S
        if y_px[index] < np.max(y_px[window]):                  # not the lowest point (largest y) nearby
            continue
        before = window & (times < times[index])
        after = window & (times > times[index])
        if before.sum() < MIN_FRAMES_PER_SIDE or after.sum() < MIN_FRAMES_PER_SIDE:
            continue
        if y_px[index] - y_px[before].min() < min_travel or y_px[index] - y_px[after].min() < min_travel:
            continue
        # The touch is between the previous and the next frame.
        bounce, _ = _fit_bounce(times[window], y_px[window], int(np.flatnonzero(window).tolist().index(index)),
                                times[index - 1], times[index + 1])
        if not bounces or bounce - bounces[-1] > BOUNCE_WINDOW_S:
            bounces.append(bounce)
    return np.array(bounces)


def offset_from_bounces(side_bounces, behind_bounces, tolerance_s=BOUNCE_MATCH_TOLERANCE_S, near=None,
                        near_window_s=0.15):
    """
    Shift that pairs the most bounces of the two views (ties: smallest spread).
    near: a rough shift (e.g. from the audio); only shifts within near_window_s of
          it are tried. This removes the "paired the wrong dribble" error when a
          view misses one bounce.
    Returns (offset_s, number of paired bounces); (nan, 0) if there is no bounce.
    """
    side_bounces, behind_bounces = np.asarray(side_bounces), np.asarray(behind_bounces)
    if len(side_bounces) == 0 or len(behind_bounces) == 0:
        return np.nan, 0
    best = (0, np.inf, np.nan)                                # pairs, spread, offset
    for candidate in (behind_bounces[:, None] - side_bounces[None, :]).ravel():
        if near is not None and np.isfinite(near) and abs(candidate - near) > near_window_s:
            continue
        shifted = side_bounces + candidate
        gaps = behind_bounces[None, :] - shifted[:, None]
        nearest = gaps[np.arange(len(shifted)), np.argmin(np.abs(gaps), axis=1)]
        paired = np.abs(nearest) <= tolerance_s
        if not paired.any():
            continue
        offset = candidate + float(np.mean(nearest[paired]))
        spread = float(np.std(nearest[paired]))
        if (paired.sum(), -spread) > (best[0], -best[1]):
            best = (int(paired.sum()), spread, offset)
    return best[2], best[0]


def sync_offset(side_track, behind_track, side_video=None, behind_video=None, max_audio_disagreement_s=0.05):
    """
    behind_time = side_time + offset. Uses the dribble bounces; the audio is the
    fallback (no bounce seen in both views) and a cross-check.
    Returns (offset_s, info dict with the method and both estimates).
    """
    audio_offset = np.nan
    if side_video is not None and behind_video is not None:
        try:
            audio_offset = find_offset(side_video, behind_video)
        except (subprocess.CalledProcessError, RuntimeError, ValueError):
            audio_offset = np.nan                              # e.g. a clip without audio

    side_bounces = bounce_times(side_track["time_s"], side_track["y_px"], side_track["w_px"])
    behind_bounces = bounce_times(behind_track["time_s"], behind_track["y_px"], behind_track["w_px"])
    # Audio as the rough guide for which bounce pairs with which. Without audio, pair the bounces freely.
    # With audio but no bounce pair near it, the audio is used: pairing freely then picks unrelated bounces
    # (session1: offsets of 1.1-2.3 s for clips the split had already aligned to within 0.03 s).
    visual_offset, pairs = offset_from_bounces(side_bounces, behind_bounces, near=audio_offset)
    if not np.isfinite(visual_offset) and not np.isfinite(audio_offset):
        visual_offset, pairs = offset_from_bounces(side_bounces, behind_bounces)

    info = {"side_bounces": side_bounces.tolist(), "behind_bounces": behind_bounces.tolist(),
            "paired_bounces": pairs, "visual_offset_s": visual_offset, "audio_offset_s": audio_offset}
    if np.isfinite(visual_offset):
        info["method"] = "dribble bounce"
        info["audio_agrees"] = (bool(abs(visual_offset - audio_offset) <= max_audio_disagreement_s)
                                if np.isfinite(audio_offset) else None)
        return float(visual_offset), info
    if np.isfinite(audio_offset):
        info["method"] = "audio"
        return float(audio_offset), info
    raise ValueError("cannot synchronize: no dribble bounce seen in both videos and no usable audio")
