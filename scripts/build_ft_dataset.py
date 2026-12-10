"""
Build the NBA free-throw dataset from the downloaded games.

Output (common trajectory format, see src/trajectory.py):
    data/processed/ft_shots.parquet    one row per free throw (label + metadata)
    data/processed/ft_frames.parquet   ball frames (t, along, lateral, height)

Usage:
    python scripts/build_ft_dataset.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.nba.pbp_loader import load_play_by_play  # noqa: E402
from src.nba.shot_extractor import extract_free_throws  # noqa: E402
from src.nba.sportvu_loader import load_ball_track  # noqa: E402
from src.common.trajectory import trajectories_to_tables  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    args = parser.parse_args()

    tracks_dir = args.data_dir / "processed" / "ball_tracks"
    events_dir = args.data_dir / "raw" / "events"

    all_trajectories, summaries = [], []
    for track_path in sorted(tracks_dir.glob("*.parquet")):
        events_path = events_dir / f"{track_path.stem}.csv"
        if not events_path.exists():
            print(f"skip {track_path.stem}: no play-by-play file")
            continue
        trajectories, summary = extract_free_throws(load_ball_track(track_path), load_play_by_play(events_path))
        all_trajectories.extend(trajectories)
        summaries.append(summary)
        print(f"{summary['game_id']}: {summary['matched']}/{summary['pbp_free_throws']} matched, "
              f"{summary['outliers']} outliers removed")

    shots_table, frames_table = trajectories_to_tables(all_trajectories)
    output_dir = args.data_dir / "processed"
    shots_table.to_parquet(output_dir / "ft_shots.parquet", index=False)
    frames_table.to_parquet(output_dir / "ft_frames.parquet", index=False)

    summary_table = pd.DataFrame(summaries)
    summary_table.to_csv(output_dir / "ft_extraction_summary.csv", index=False)
    total_pbp, total_matched = summary_table["pbp_free_throws"].sum(), summary_table["matched"].sum()
    print(f"\nGames: {len(summary_table)}  free throws kept: {total_matched}/{total_pbp} "
          f"({100 * total_matched / max(total_pbp, 1):.1f}%)")
    print(f"Made rate: {shots_table['made'].mean():.3f}  (made {int(shots_table['made'].sum())}, "
          f"missed {int((1 - shots_table['made']).sum())})")


if __name__ == "__main__":
    main()
