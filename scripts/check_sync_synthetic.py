"""
Check the dribble-bounce time sync on synthetic ball tracks with a known shift.

A dribble is simulated with real physics (ball pushed down from the hand,
gravity, floor bounce with energy loss, caught again), then "filmed" by two
cameras: each starts recording at a random moment, has its own frame rate,
pixel scale, YOLO-like position noise and missed frames. The recovered shift
is compared with the true one.

Usage:
    python scripts/check_sync_synthetic.py --trials 300
Output:
    results/sync/sync_synthetic.csv  (one row per trial and setting)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.constants import BALL_RADIUS_M, GRAVITY_MPS2  # noqa: E402
from src.sync_views import bounce_times, offset_from_bounces  # noqa: E402

HAND_HEIGHT_M = 1.0
RESTITUTION = 0.8


def dribble_height(clock, dribbles, rng):
    """Ball-center height (m) at the given times for `dribbles` dribbles, then the ball is held."""
    events, time_s = [], 0.5                                   # (start, push speed, hold after catch)
    for _ in range(dribbles):
        push = rng.uniform(2.0, 4.0)
        fall = (-push + np.sqrt(push ** 2 + 2 * GRAVITY_MPS2 * (HAND_HEIGHT_M - BALL_RADIUS_M))) / GRAVITY_MPS2
        up_speed = RESTITUTION * (push + GRAVITY_MPS2 * fall)
        rise = (up_speed - np.sqrt(max(up_speed ** 2 - 2 * GRAVITY_MPS2 * (HAND_HEIGHT_M - BALL_RADIUS_M), 0))) / GRAVITY_MPS2
        events.append((time_s, push, fall, up_speed, rise))
        time_s += fall + rise + rng.uniform(0.2, 0.6)
    height = np.full_like(clock, HAND_HEIGHT_M)
    true_bounces = []
    for start, push, fall, up_speed, rise in events:
        down = (clock >= start) & (clock < start + fall)
        tau = clock[down] - start
        height[down] = HAND_HEIGHT_M - push * tau - 0.5 * GRAVITY_MPS2 * tau ** 2
        up = (clock >= start + fall) & (clock < start + fall + rise)
        tau = clock[up] - start - fall
        height[up] = BALL_RADIUS_M + up_speed * tau - 0.5 * GRAVITY_MPS2 * tau ** 2
        true_bounces.append(start + fall)
    return height, time_s, np.array(true_bounces)


def film(height_fn, duration, start_clock, fps, pixels_per_meter, noise_px, miss_rate, rng):
    """Frame times on the camera's own clock + noisy pixel y and ball width (NaN = missed frame)."""
    camera_times = np.arange(0, duration, 1 / fps) + rng.uniform(0, 1 / fps)
    clock = camera_times + start_clock
    y_px = 900 - height_fn(clock) * pixels_per_meter + rng.normal(0, noise_px, len(clock))
    y_px[rng.random(len(clock)) < miss_rate] = np.nan
    width_px = np.full(len(clock), 2 * BALL_RADIUS_M * pixels_per_meter)
    return camera_times, y_px, width_px


def run_trial(rng, side_fps, behind_fps, noise_px, miss_rate, dribbles):
    clock = np.linspace(0, 10, 100_001)
    height, end_time, _ = dribble_height(clock, dribbles, rng)
    height_fn = lambda t: np.interp(t, clock, height)                      # noqa: E731
    side_start, behind_start = rng.uniform(0, 0.3), rng.uniform(-0.3, 0.3)
    duration = end_time + 0.5
    side = film(height_fn, duration - side_start, side_start, side_fps, rng.uniform(60, 140), noise_px, miss_rate, rng)
    behind = film(height_fn, duration - behind_start, behind_start, behind_fps, rng.uniform(40, 100), noise_px,
                  miss_rate, rng)
    # A moment at clock c has side time c - side_start and behind time c - behind_start.
    true_offset = side_start - behind_start
    side_bounces = bounce_times(*side)
    behind_bounces = bounce_times(*behind)
    estimate, pairs = offset_from_bounces(side_bounces, behind_bounces)
    # With a rough audio estimate (simulated as the truth +- 0.1 s) guiding the pairing.
    rough_audio = true_offset + rng.uniform(-0.1, 0.1)
    guided, _ = offset_from_bounces(side_bounces, behind_bounces, near=rough_audio)
    return {"true_offset_s": true_offset, "estimated_offset_s": estimate, "paired_bounces": pairs,
            "error_ms": 1000 * (estimate - true_offset), "audio_guided_error_ms": 1000 * (guided - true_offset)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "sync" / "sync_synthetic.csv")
    args = parser.parse_args()

    settings = [  # side fps, behind fps, position noise (px), missed frames, dribbles
        (30, 30, 2.0, 0.05, 1), (30, 60, 2.0, 0.05, 1), (60, 60, 2.0, 0.05, 1),
        (30, 30, 2.0, 0.05, 2), (30, 30, 4.0, 0.15, 1),
    ]
    rng = np.random.default_rng(0)
    rows = []
    for side_fps, behind_fps, noise_px, miss_rate, dribbles in settings:
        for _ in range(args.trials):
            row = run_trial(rng, side_fps, behind_fps, noise_px, miss_rate, dribbles)
            row.update(side_fps=side_fps, behind_fps=behind_fps, noise_px=noise_px, miss_rate=miss_rate,
                       dribbles=dribbles)
            rows.append(row)
    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)

    keys = ["side_fps", "behind_fps", "noise_px", "miss_rate", "dribbles"]
    summary = table.groupby(keys).agg(
        found=("estimated_offset_s", lambda values: float(np.isfinite(values).mean())),
        median_abs_error_ms=("error_ms", lambda values: float(np.nanmedian(np.abs(values)))),
        p95_abs_error_ms=("error_ms", lambda values: float(np.nanpercentile(np.abs(values), 95))),
        max_abs_error_ms=("error_ms", lambda values: float(np.nanmax(np.abs(values)))),
        audio_guided_max_ms=("audio_guided_error_ms", lambda values: float(np.nanmax(np.abs(values)))))
    print(summary.round(2).to_string())
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
