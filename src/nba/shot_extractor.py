"""
Find every free throw in a SportVU ball track and attach its made/missed label.

Why not match on the SportVU "eventId" (= play-by-play EVENTNUM)?
    Consecutive free throws ("1 of 2" and "2 of 2") share the *same* tracking
    window, so matching by event id gives both free throws the same flight
    and silently corrupts labels. Instead we use the fact that the game clock
    is stopped during free throws:
      1. group play-by-play free throws by (period, game clock),
      2. take all ball frames recorded while the clock shows that time,
      3. detect ball flights launched from the free-throw line,
      4. pair flights and free throws in time order.
    Groups where the number of flights differs from the number of free throws
    are dropped (counted in the returned summary).
"""

import numpy as np

from src.common.constants import (
    FEET_TO_METERS,
    FREE_THROW_DISTANCE_M,
    LEFT_RIM_XY_FT,
    RELEASE_HEIGHT_M,
    RIGHT_RIM_XY_FT,
    RIM_HEIGHT_M,
    SPORTVU_FPS,
)
from src.nba.pbp_loader import free_throws_from_play_by_play
from src.common.trajectory import Trajectory

RIM_XY_M = np.array([LEFT_RIM_XY_FT, RIGHT_RIM_XY_FT]) * FEET_TO_METERS

# Flight detection thresholds
MIN_APEX_ABOVE_RIM_M = 0.3
RELEASE_DISTANCE_RANGE_M = (FREE_THROW_DISTANCE_M - 0.9, FREE_THROW_DISTANCE_M + 0.6)
FRAMES_BEFORE_RELEASE = 12
SECONDS_AFTER_RELEASE = 1.8

# Outlier filter: a normal free throw arcs 3.6-4.8 m high.
APEX_HEIGHT_RANGE_M = (RIM_HEIGHT_M + MIN_APEX_ABOVE_RIM_M, 5.2)


def detect_flights(times, positions):
    """
    Detect shot flights in a stretch of ball frames.

    A flight starts when the ball rises through RELEASE_HEIGHT_M and must reach
    rim height + MIN_APEX_ABOVE_RIM_M before falling back.
    Returns a list of (release_index, release_time, apex_index).
    """
    heights = positions[:, 2]
    flights = []
    index = 1
    while index < len(heights):
        if not (heights[index - 1] < RELEASE_HEIGHT_M <= heights[index]):
            index += 1
            continue

        # Follow the ball until it falls clearly below the release height.
        end_index = index
        while end_index + 1 < len(heights) and heights[end_index + 1] >= RELEASE_HEIGHT_M - 0.3:
            end_index += 1
        apex_index = index + int(np.argmax(heights[index : end_index + 1]))

        if heights[apex_index] >= RIM_HEIGHT_M + MIN_APEX_ABOVE_RIM_M:
            fraction = (RELEASE_HEIGHT_M - heights[index - 1]) / (heights[index] - heights[index - 1])
            release_time = times[index - 1] + fraction * (times[index] - times[index - 1])
            flights.append((index, release_time, apex_index))
        index = end_index + 1
    return flights


def to_shot_frame(positions_xyz, rim_xy, release_xy):
    """Rotate court (x, y, z) into (along, lateral, height) relative to the target rim."""
    forward = rim_xy - release_xy
    forward = forward / np.linalg.norm(forward)
    sideways = np.array([-forward[1], forward[0]])     # forward turned 90 deg counter-clockwise = shooter's left
    offset_xy = positions_xyz[:, :2] - rim_xy
    along = -(offset_xy @ forward)      # positive while the ball is short of the rim
    lateral = offset_xy @ sideways
    return along, lateral, positions_xyz[:, 2]


def extract_free_throws(ball_track, play_by_play):
    """
    Match play-by-play free throws to ball flights for one game.

    Returns (list[Trajectory], summary dict).
    """
    game_id = ball_track.attrs.get("game_id", "unknown")
    pbp_free_throws = free_throws_from_play_by_play(play_by_play)
    summary = {"game_id": game_id, "pbp_free_throws": len(pbp_free_throws), "matched": 0,
               "dropped_groups": 0, "outliers": 0}

    times_all = ball_track["time_s"].to_numpy()
    positions_all = ball_track[["x_m", "y_m", "z_m"]].to_numpy()
    periods_all = ball_track["period"].to_numpy()
    clocks_all = ball_track["game_clock_s"].to_numpy()

    trajectories = []
    for (period, clock_s), group in pbp_free_throws.groupby(["PERIOD", "clock_s"], sort=False):
        # --- 1. Frames while the clock shows this time (PCTIMESTRING drops decimals).
        frame_mask = (periods_all == period) & (clocks_all >= clock_s) & (clocks_all < clock_s + 1.0)
        frame_indices = np.flatnonzero(frame_mask)
        if len(frame_indices) == 0:
            summary["dropped_groups"] += 1
            continue

        # --- 2. Detect flights (extend the window: the last flight may end after the clock restarts).
        last_index = min(frame_indices[-1] + int(SECONDS_AFTER_RELEASE * SPORTVU_FPS), len(times_all) - 1)
        window = np.arange(frame_indices[0], last_index + 1)
        flights = detect_flights(times_all[window], positions_all[window])

        # --- 3. Keep flights launched from the free-throw line while the clock was stopped.
        valid_flights = []
        for release_local, release_time, apex_local in flights:
            release_index = window[release_local]
            if not frame_mask[release_index]:
                continue
            apex_xy = positions_all[window[apex_local], :2]
            rim_xy = RIM_XY_M[np.argmin(np.linalg.norm(RIM_XY_M - apex_xy, axis=1))]
            release_distance = float(np.linalg.norm(positions_all[release_index, :2] - rim_xy))
            if RELEASE_DISTANCE_RANGE_M[0] <= release_distance <= RELEASE_DISTANCE_RANGE_M[1]:
                valid_flights.append((release_index, release_time, rim_xy, release_distance,
                                      float(positions_all[window[apex_local], 2])))

        if len(valid_flights) != len(group):
            summary["dropped_groups"] += 1
            continue

        # --- 4. Pair in time order and convert to the common trajectory format.
        for pbp_row, (release_index, release_time, rim_xy, release_distance, apex_height) in zip(
            group.to_dict("records"), valid_flights
        ):
            if not (APEX_HEIGHT_RANGE_M[0] <= apex_height <= APEX_HEIGHT_RANGE_M[1]):
                summary["outliers"] += 1
                continue
            start = max(release_index - FRAMES_BEFORE_RELEASE, 0)
            stop = int(np.searchsorted(times_all, release_time + SECONDS_AFTER_RELEASE))
            along, lateral, height = to_shot_frame(positions_all[start:stop], rim_xy, positions_all[release_index, :2])
            trajectories.append(
                Trajectory(
                    t=times_all[start:stop] - release_time,
                    along=along,
                    lateral=lateral,
                    height=height,
                    made=int(pbp_row["made"]),
                    shot_id=f"{game_id}_{int(pbp_row['EVENTNUM'])}",
                    meta={
                        "game_id": game_id,
                        "event_num": int(pbp_row["EVENTNUM"]),
                        "period": int(period),
                        "clock": pbp_row["PCTIMESTRING"],
                        "shooter": pbp_row["shooter"],
                        "shooter_id": int(pbp_row["shooter_id"]),
                        "release_distance_m": release_distance,
                        "apex_height_m": apex_height,
                    },
                )
            )
            summary["matched"] += 1
    return trajectories, summary
