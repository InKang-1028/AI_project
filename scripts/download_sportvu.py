"""
Download NBA SportVU tracking logs (2015-16 season) and their play-by-play.

Source: https://github.com/sealneaward/nba-movement-data (mirror of the
public SportVU release). Each game is a .7z archive holding one JSON file
(~100 MB unpacked). To save disk space, every game is converted straight
into a small ball-only Parquet file and the JSON is deleted.

Usage:
    python scripts/download_sportvu.py --num-games 2      # quick format check
    python scripts/download_sportvu.py --num-games 25     # experiment set
"""

import argparse
import sys
from pathlib import Path

import py7zr
import requests

# Allow "python scripts/xxx.py" from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.nba.sportvu_loader import convert_game_json_to_ball_track  # noqa: E402

GITHUB_API_LIST_URL = "https://api.github.com/repos/sealneaward/nba-movement-data/contents/data"
RAW_BASE_URL = "https://raw.githubusercontent.com/sealneaward/nba-movement-data/master/data"


def list_available_archives():
    """Return the sorted list of game archive names (e.g. '10.27.2015.DET.at.ATL.7z')."""
    response = requests.get(GITHUB_API_LIST_URL, timeout=30)
    response.raise_for_status()
    archive_names = [item["name"] for item in response.json() if item["name"].endswith(".7z")]

    # Sort chronologically: names start with MM.DD.YYYY.
    def date_key(name):
        month, day, year = name.split(".")[:3]
        return (year, month, day, name)

    return sorted(archive_names, key=date_key)


def download_file(url, destination_path):
    """Stream a file from `url` to `destination_path`."""
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(destination_path, "wb") as output_file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                output_file.write(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-games", type=int, default=2, help="number of games to download (chronological)")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--keep-json", action="store_true", help="keep the large raw JSON files")
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    tracks_dir = args.data_dir / "processed" / "ball_tracks"
    events_dir = args.data_dir / "raw" / "events"
    for directory in (raw_dir, tracks_dir, events_dir):
        directory.mkdir(parents=True, exist_ok=True)

    archive_names = list_available_archives()[: args.num_games]
    print(f"Downloading {len(archive_names)} games into {args.data_dir}")

    for game_index, archive_name in enumerate(archive_names, start=1):
        archive_path = raw_dir / archive_name
        marker_path = raw_dir / (archive_name + ".done")  # records the game id once processed
        if marker_path.exists():
            print(f"[{game_index}/{len(archive_names)}] {archive_name}: already processed")
            continue

        # --- 1. Download and unpack the tracking archive -------------------
        print(f"[{game_index}/{len(archive_names)}] {archive_name}: downloading")
        download_file(f"{RAW_BASE_URL}/{archive_name}", archive_path)
        with py7zr.SevenZipFile(archive_path, mode="r") as archive:
            json_names = [name for name in archive.getnames() if name.endswith(".json")]
            archive.extractall(path=raw_dir)
        json_path = raw_dir / json_names[0]
        game_id = json_path.stem

        # --- 2. Keep only the ball positions (small Parquet file) ---------
        convert_game_json_to_ball_track(json_path, tracks_dir / f"{game_id}.parquet")

        # --- 3. Play-by-play for free-throw labels -------------------------
        download_file(f"{RAW_BASE_URL}/events/{game_id}.csv", events_dir / f"{game_id}.csv")

        # --- 4. Clean up big files ----------------------------------------
        archive_path.unlink()
        if not args.keep_json:
            json_path.unlink()
        marker_path.write_text(game_id)
        print(f"    game {game_id}: done")


if __name__ == "__main__":
    main()
