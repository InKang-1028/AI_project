"""
Swish or Miss - analyse a whole shooting session and write a shooting report.

    videos -> YOLO11 ball track -> 3-D trajectory -> P(made) while in the air
           -> session report: what to work on first (src/shooting_report.py)

Modes
    split        cut one long recording per camera into one clip per shot (src/shot_splitter.py):
                 --side / --behind are the whole-session videos, the folder is where the
                 clips go (shot01_side.mp4, shot01_behind.mp4, ..., splits.csv)
    video        a folder of clips, one shot per clip. "<name>_side.mp4" (+ optional
                 "<name>_behind.mp4" for left/right) or plain "<name>.mp4" (side only).
                 Optional outcomes.csv (clip,made) with the real results; otherwise the
                 outcome seen in the video is used.
    trajectories a folder of trajectory CSVs (t, along, lateral, height), e.g. the
                 trajectories/ folder written by an earlier "video" run (no YOLO needed)
    nba          demo on one NBA player's real free throws (SportVU tracking data)

Usage
    python swish.py split data/our_shots/session1 --side raw/side.mp4 --behind raw/behind.mp4 \
        --rim-side 1530,412 --rim-behind 962,388
    python swish.py video data/our_shots/session1 --rim-side 1530,412 --rim-behind 962,388
    python swish.py trajectories results/report/session1/trajectories
    python swish.py nba --shooter "DeAndre Jordan"

Output (default results/report/<name>/): report.md, report.json, shots.csv,
rim_top_view.png, arcs_side_view.png, trajectories/*.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.ft_classifier import DEFAULT_MODEL_PATH, FreeThrowClassifier, video_model_path  # noqa: E402
from src.shooting_report import Shot, measure_shot, write_report  # noqa: E402
from src.trajectory import Trajectory, tables_to_trajectories  # noqa: E402

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi"}
DECISION_TIME_S = 0.4


def parse_point(text):
    x, y = (float(value) for value in text.split(","))
    return x, y


def live_probability(classifier, trajectory, decision_time):
    """P(made) the app would show at `decision_time` seconds after release."""
    from src.video_pipeline import probabilities_over_time

    probabilities = probabilities_over_time(classifier, trajectory, max_time=decision_time)
    return float(probabilities["probability"].iloc[-1]) if len(probabilities) else np.nan


def to_shot(trajectory, classifier, decision_time):
    measured, reason = measure_shot(trajectory, return_reason=True)
    if measured is None:
        print(f"  {trajectory.shot_id}: skipped - {reason}")
        return None
    params, measurements = measured
    return Shot(trajectory.shot_id, params, measurements, made=int(trajectory.made),
                p_made=live_probability(classifier, trajectory, decision_time))


# ---------------------------------------------------------------------------
def clips_in(folder):
    """{clip name: (side video, behind video or None)}."""
    videos = sorted(path for path in folder.iterdir() if path.suffix.lower() in VIDEO_SUFFIXES)
    behind = {path.stem[: -len("_behind")]: path for path in videos if path.stem.endswith("_behind")}
    clips = {}
    for path in videos:
        if path.stem.endswith("_behind"):
            continue
        name = path.stem[: -len("_side")] if path.stem.endswith("_side") else path.stem
        clips[name] = (path, behind.get(name))
    return clips


def per_clip_rims(folder):
    """{clip: {"side": (x, y), "behind": (x, y)}} from the rim columns of splits.csv (swish.py split)."""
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
    if rims:
        print(f"  rim position per clip from {path.name} (camera drift tracked)")
    return rims


def trajectories_from_videos(folder, rim_side, rim_behind, trajectory_dir, side_band=False):
    from src.ball_detector import BallDetector
    from src.shot_splitter import rim_band
    from src.video_pipeline import add_behind_view, side_video_to_trajectory

    outcomes = {}
    if (folder / "outcomes.csv").exists():
        table = pd.read_csv(folder / "outcomes.csv")
        outcomes = dict(zip(table["clip"].astype(str), table["made"].astype(int)))

    rims = per_clip_rims(folder)
    detector = BallDetector()
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    trajectories = []
    for name, (side_video, behind_video) in clips_in(folder).items():
        print(f"  {name}: {side_video.name}" + (f" + {behind_video.name}" if behind_video else ""))
        clip_rim_side = rims.get(name, {}).get("side", rim_side)
        clip_rim_behind = rims.get(name, {}).get("behind", rim_behind)
        try:
            region = rim_band(side_video, clip_rim_side[1]) if side_band else None
            result = side_video_to_trajectory(side_video, clip_rim_side, detector, region=region)
            if behind_video is not None and clip_rim_behind is not None:
                add_behind_view(result, side_video, behind_video, clip_rim_behind, detector)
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


def trajectories_from_csvs(folder):
    trajectories = []
    for path in sorted(folder.glob("*.csv")):
        frame = pd.read_csv(path)
        made = int(frame["made"].iloc[0]) if "made" in frame else -1
        trajectories.append(Trajectory.from_frame(frame, made=made, shot_id=path.stem))
    return trajectories


def trajectories_from_nba(shooter, max_shots):
    data_dir = REPO_ROOT / "data" / "processed"
    shots = pd.read_parquet(data_dir / "ft_shots.parquet")
    chosen = shots[shots["shooter"].str.lower() == shooter.lower()]
    if chosen.empty:
        counts = shots["shooter"].value_counts()
        sys.exit(f"No free throws for '{shooter}'. Players with the most: {', '.join(counts.index[:10])}")
    chosen = chosen.head(max_shots)
    frames = pd.read_parquet(data_dir / "ft_frames.parquet")
    return tables_to_trajectories(chosen, frames[frames["shot_id"].isin(chosen["shot_id"])])


# ---------------------------------------------------------------------------
def split(parser, args):
    from src.shot_splitter import split_session

    if args.folder is None or args.side is None or args.rim_side is None:
        parser.error("split mode needs the output folder, --side and --rim-side x,y")
    shot_times = [float(value) for value in args.shot_times.split(",")] if args.shot_times else None
    print(f"split {args.side.name}" + (f" + {args.behind.name}" if args.behind else "") + f" -> {args.folder}")
    table = split_session(args.side, args.folder, args.rim_side, args.behind, args.rim_behind,
                          offset_s=args.offset, shot_times=shot_times, start_s=args.start, end_s=args.end,
                          paired_only=args.paired_only)
    print(f"{len(table)} clips -> {args.folder} (check them, then: python swish.py video {args.folder} "
          f"--rim-side ... [--rim-behind ...])")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["split", "video", "trajectories", "nba"])
    parser.add_argument("folder", nargs="?", type=Path,
                        help="clips (video), CSVs (trajectories) or the output folder (split)")
    parser.add_argument("--side", type=Path, help="split: whole-session side video")
    parser.add_argument("--behind", type=Path, help="split: whole-session behind video (optional)")
    parser.add_argument("--start", type=float, default=0.0,
                        help="split: ignore shots before this time of the side video (s), e.g. camera set-up")
    parser.add_argument("--end", type=float, help="split: ignore shots after this time of the side video (s)")
    parser.add_argument("--shot-times", help="split: comma-separated side-video times (s) of the shots, "
                                             "instead of finding them")
    parser.add_argument("--paired-only", action="store_true",
                        help="split: only shots both cameras saw (no side-only clips)")
    parser.add_argument("--offset", type=float, help="split: behind time - side time (s), instead of measuring it")
    parser.add_argument("--rim-side", type=parse_point, help="rim center x,y in the side video (pixels)")
    parser.add_argument("--rim-behind", type=parse_point, help="rim center x,y in the behind video (pixels)")
    parser.add_argument("--shooter", help="NBA player name (nba mode)")
    parser.add_argument("--max-shots", type=int, default=40)
    parser.add_argument("--side-band", action="store_true",
                        help="video: run YOLO on a band around the rim row of the side video only "
                             "(a far side camera: the ball is small; same crop as split)")
    parser.add_argument("--decision-time", type=float, default=DECISION_TIME_S)
    parser.add_argument("--classifier", type=Path,
                        help="default: video-trained model for video / trajectories, the NBA model for nba")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.mode == "split":
        return split(parser, args)
    if args.mode == "nba":
        if not args.shooter:
            parser.error("nba mode needs --shooter")
        name = args.shooter.lower().replace(" ", "_")
    else:
        if args.folder is None or not args.folder.is_dir():
            parser.error(f"{args.mode} mode needs an existing folder")
        name = args.folder.name if args.folder.name != "trajectories" else args.folder.parent.name
    output_dir = args.output_dir or REPO_ROOT / "results" / "report" / name

    print("1/3 trajectories")
    if args.mode == "video":
        if args.rim_side is None:
            parser.error("video mode needs --rim-side x,y")
        trajectories = trajectories_from_videos(args.folder, args.rim_side, args.rim_behind,
                                                output_dir / "trajectories", side_band=args.side_band)
    elif args.mode == "trajectories":
        trajectories = trajectories_from_csvs(args.folder)
    else:
        trajectories = trajectories_from_nba(args.shooter, args.max_shots)
        print("  note: the classifier was trained on all NBA games, these shots included (demo only)")
    print(f"  {len(trajectories)} trajectories")

    print("2/3 measurements and live predictions")
    classifier_path = args.classifier or (DEFAULT_MODEL_PATH if args.mode == "nba" else video_model_path())
    classifier = FreeThrowClassifier.load(classifier_path)
    print(f"  classifier: {classifier_path.name}")
    shots = [shot for shot in (to_shot(trajectory, classifier, args.decision_time) for trajectory in trajectories)
             if shot is not None]
    if not shots:
        sys.exit("No usable shot.")

    print("3/3 report")
    report = write_report(shots, classifier, output_dir)
    print()
    print((output_dir / "report.md").read_text())
    print(f"Saved -> {output_dir}")
    return report


if __name__ == "__main__":
    main()
