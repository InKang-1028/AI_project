"""
Load NBA SportVU tracking logs and extract a clean ball trajectory per game.

Raw JSON layout (one file per game):
    {"gameid": ..., "events": [{"eventId": ..., "moments": [moment, ...]}, ...]}
    moment = [period, unix_time_ms, game_clock_s, shot_clock_s, None,
              [[team_id, player_id, x_ft, y_ft, z_ft], ...]]
The ball is the entry with team_id == -1. Consecutive events overlap, so the
same moment can appear several times: we de-duplicate by timestamp.

Output: a DataFrame sorted by time with columns
    period, game_clock_s, shot_clock_s, time_s, x_m, y_m, z_m
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.constants import FEET_TO_METERS

BALL_TEAM_ID = -1


def parse_ball_track_from_json(json_path):
    """Read one raw SportVU game JSON and return its de-duplicated ball track."""
    with open(json_path, "r") as json_file:
        game = json.load(json_file)

    rows = []
    for event in game["events"]:
        for moment in event["moments"]:
            period, unix_ms, game_clock, shot_clock, _, entities = moment
            ball_entries = [entity for entity in entities if entity[0] == BALL_TEAM_ID]
            if not ball_entries:
                continue  # tracking lost the ball in this frame
            _, _, x_ft, y_ft, z_ft = ball_entries[0]
            rows.append((period, game_clock, shot_clock, unix_ms, x_ft, y_ft, z_ft))

    track = pd.DataFrame(rows, columns=["period", "game_clock_s", "shot_clock_s", "unix_ms", "x_ft", "y_ft", "z_ft"])

    # Overlapping events repeat moments -> keep one row per timestamp.
    track = track.drop_duplicates(subset="unix_ms").sort_values("unix_ms").reset_index(drop=True)

    # Convert to SI units used everywhere else in the project.
    track["time_s"] = (track["unix_ms"] - track["unix_ms"].iloc[0]) / 1000.0
    for axis in ("x", "y", "z"):
        track[f"{axis}_m"] = track[f"{axis}_ft"] * FEET_TO_METERS
    track["shot_clock_s"] = track["shot_clock_s"].astype(float)  # None -> NaN

    track.attrs["game_id"] = str(game["gameid"])
    return track[["period", "game_clock_s", "shot_clock_s", "time_s", "x_m", "y_m", "z_m"]]


def convert_game_json_to_ball_track(json_path, parquet_path):
    """Parse a raw game JSON and save the compact ball track as Parquet."""
    track = parse_ball_track_from_json(json_path)
    Path(parquet_path).parent.mkdir(parents=True, exist_ok=True)
    track.to_parquet(parquet_path, index=False)
    return track


def load_ball_track(parquet_path):
    """Load a ball track previously saved by `convert_game_json_to_ball_track`."""
    track = pd.read_parquet(parquet_path)
    track.attrs["game_id"] = Path(parquet_path).stem
    return track


def ball_positions_array(track):
    """Return (time_s, positions[N, 3]) numpy arrays from a ball-track DataFrame."""
    return track["time_s"].to_numpy(), np.stack([track["x_m"], track["y_m"], track["z_m"]], axis=1)
