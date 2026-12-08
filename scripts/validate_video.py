"""
Validate the video pipeline on our own free throws (plan section 6.3) and
run E7 (prediction accuracy on our shots).

Checks per clip
    1. ball detection   : share of flight frames with a ball        (pass >= 80 %)
    2. pixel -> meter   : gravity-ruler scale vs ball-size scale     (pass within 5 %)
    3. gravity check    : g measured with the ball-size scale        (pass 9.8 +- 0.5)
    4. two cameras      : sync offset from the dribble bounce or audio (only if a behind clip is given)
    5. trajectory       : a made shot should cross rim height inside the rim
    6. prediction (E7)  : NBA-trained model vs our label

Input: data/our_shots/labels.csv with columns
    clip_id, made, shooter, side_video, rim_side_x, rim_side_y
    [, behind_video, rim_behind_x, rim_behind_y]
Videos are looked up relative to data/our_shots/.

Each processed clip writes data/our_shots/trajectories/<clip_id>.csv
(committed to the repo), so graders can re-run E7 without the videos:
    python scripts/validate_video.py --from-trajectories

Usage:
    python scripts/validate_video.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.ft_classifier import FreeThrowClassifier, video_model_path  # noqa: E402
from src.trajectory import Trajectory  # noqa: E402
from src.video_pipeline import observed_outcome, probabilities_over_time  # noqa: E402

DETECTION_RATE_PASS = 0.80
SCALE_AGREEMENT_PASS = 0.05
DECISION_TIMES_S = (0.2, 0.3, 0.4, 0.5, 0.6)


def process_clip(row, shots_dir, detector, classifier):
    """Run the full video pipeline for one labelled clip -> (check dict, Trajectory)."""
    from src.video_pipeline import add_behind_view, side_video_to_trajectory

    side_path = shots_dir / row["side_video"]
    result = side_video_to_trajectory(side_path, (row["rim_side_x"], row["rim_side_y"]), detector)
    checks = {
        "detection_rate": result.detection_rate,
        "check1_detection": result.detection_rate >= DETECTION_RATE_PASS,
        "scale_mm_per_px": 1000 * result.calibration.meters_per_pixel,
        "scale_agreement": result.gravity["scale_agreement"],
        "check2_scale": abs(result.gravity["scale_agreement"] - 1) <= SCALE_AGREEMENT_PASS,
        "measured_g": result.gravity["measured_g"],
        "check3_gravity": result.gravity["passed"],
    }
    behind_video = row.get("behind_video")
    if isinstance(behind_video, str) and behind_video:
        add_behind_view(result, side_path, shots_dir / behind_video, (row["rim_behind_x"], row["rim_behind_y"]), detector)
        checks["sync_offset_s"] = result.trajectory.meta.get("sync_offset_s")
        checks["sync_method"] = result.sync.get("method")
        checks["sync_paired_bounces"] = result.sync.get("paired_bounces")
        checks["sync_audio_agrees"] = result.sync.get("audio_agrees")
    return checks, result.trajectory


def evaluate_trajectory(trajectory, classifier, made_label):
    """Check 5 + E7 numbers for one trajectory."""
    outcome = observed_outcome(trajectory)
    probabilities = probabilities_over_time(classifier, trajectory)
    row = {"observed_outcome": outcome,
           "check5_trajectory": (outcome == "made") == bool(made_label) if outcome != "unknown" else None,
           "model": probabilities["variant"].iloc[0] if len(probabilities) else None}
    for decision_time in DECISION_TIMES_S:
        at_time = probabilities[probabilities["obs_time"] >= decision_time - 1e-9].head(1)
        row[f"p_made_{decision_time:.1f}s"] = float(at_time["probability"].iloc[0]) if len(at_time) else np.nan
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shots-dir", type=Path, default=REPO_ROOT / "data" / "our_shots")
    parser.add_argument("--from-trajectories", action="store_true", help="skip videos, use saved trajectory CSVs")
    parser.add_argument("--yolo", default=None, help="YOLO weights (default: fine-tuned if present, else yolo11m.pt)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "e7_our_shots.csv")
    args = parser.parse_args()

    labels = pd.read_csv(args.shots_dir / "labels.csv")
    trajectories_dir = args.shots_dir / "trajectories"
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    classifier = FreeThrowClassifier.load(video_model_path())
    detector = None
    if not args.from_trajectories:
        from src.ball_detector import DEFAULT_MODEL, BallDetector

        detector = BallDetector(args.yolo or DEFAULT_MODEL)

    rows = []
    for row in labels.to_dict("records"):
        clip_id = row["clip_id"]
        trajectory_path = trajectories_dir / f"{clip_id}.csv"
        checks = {}
        try:
            if args.from_trajectories:
                trajectory = Trajectory.from_frame(pd.read_csv(trajectory_path), made=int(row["made"]), shot_id=clip_id)
            else:
                checks, trajectory = process_clip(row, args.shots_dir, detector, classifier)
                trajectory.to_frame().to_csv(trajectory_path, index=False)
        except (ValueError, FileNotFoundError) as error:
            print(f"{clip_id}: FAILED - {error}")
            rows.append({"clip_id": clip_id, "made": row["made"], "error": str(error)})
            continue
        result = {"clip_id": clip_id, "made": int(row["made"]), "shooter": row.get("shooter", ""), **checks,
                  **evaluate_trajectory(trajectory, classifier, row["made"])}
        rows.append(result)
        print(f"{clip_id}: made={row['made']}  P(made)@0.4s={result['p_made_0.4s']:.2f}  "
              + "  ".join(f"{key}={value}" for key, value in checks.items() if key.startswith("check")))

    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)

    valid = table.dropna(subset=["p_made_0.4s"]) if "p_made_0.4s" in table else table.iloc[0:0]
    print(f"\nE7 on {len(valid)} of our free throws (made rate {valid['made'].mean():.2f}):" if len(valid) else "\nNo clip processed.")
    for decision_time in DECISION_TIMES_S:
        column = f"p_made_{decision_time:.1f}s"
        if len(valid) and column in valid:
            usable = valid.dropna(subset=[column])
            accuracy = np.mean((usable[column] >= 0.5) == usable["made"].astype(bool))
            print(f"  call at {decision_time:.1f} s: accuracy {accuracy:.2f}  (n = {len(usable)})")
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
