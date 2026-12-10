"""
Play-by-play (stats.nba.com format) loader: free-throw events and their labels.

Relevant columns
    EVENTMSGTYPE        3 = free throw
    EVENTMSGACTIONTYPE  10 = "1 of 1", 11/12 = "1 of 2"/"2 of 2", 13-15 = "x of 3",
                        others = technical / flagrant / clear-path variants
    PCTIMESTRING        game clock 'MM:SS' when the event happened
    HOME/VISITORDESCRIPTION  text; a missed free throw starts with "MISS"
"""

import pandas as pd

FREE_THROW_EVENT_TYPE = 3


def load_play_by_play(csv_path):
    """Load the play-by-play CSV of one game."""
    return pd.read_csv(csv_path, dtype={"GAME_ID": str})


def game_clock_string_to_seconds(clock_string):
    """Convert 'MM:SS' to remaining seconds in the period."""
    minutes, seconds = clock_string.split(":")
    return int(minutes) * 60 + float(seconds)


def free_throws_from_play_by_play(play_by_play):
    """
    Return one row per free throw, sorted by event number, with extra columns
        made     1 = made, 0 = missed
        clock_s  game clock in seconds
        shooter  shooter name
        shooter_id
    """
    free_throws = play_by_play[play_by_play["EVENTMSGTYPE"] == FREE_THROW_EVENT_TYPE].copy()
    descriptions = free_throws["HOMEDESCRIPTION"].fillna("") + " " + free_throws["VISITORDESCRIPTION"].fillna("")
    free_throws["made"] = (~descriptions.str.contains("MISS")).astype(int)
    free_throws["clock_s"] = free_throws["PCTIMESTRING"].map(game_clock_string_to_seconds)
    free_throws["shooter"] = free_throws["PLAYER1_NAME"].fillna("unknown")
    free_throws["shooter_id"] = free_throws["PLAYER1_ID"].fillna(0).astype(int)
    return free_throws.sort_values("EVENTNUM")
