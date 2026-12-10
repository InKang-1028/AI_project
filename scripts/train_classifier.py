"""
Train the free-throw classifier on *all* NBA free throws and save it to
models/ft_classifier.joblib (shipped in the repository so users do not need
to download the tracking data to run the demo).

Experiments (scripts/run_experiments.py) use game-level cross-validation;
this script fits the final model used by the app and the CLI.

Usage:
    python scripts/train_classifier.py                  # clean NBA data -> models/ft_classifier.joblib
    python scripts/train_classifier.py --video-like     # 2 video-like copies per shot
                                                        #   -> models/ft_classifier_video.joblib
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.constants import TRAIN_NOISE_SEED  # noqa: E402
from src.model.features import build_feature_table  # noqa: E402
from src.common.seeding import set_seed  # noqa: E402
from src.model.ft_classifier import DEFAULT_MODEL_PATH, VIDEO_MODEL_PATH, FreeThrowClassifier  # noqa: E402
from src.common.trajectory import tables_to_trajectories  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--video-like", action="store_true",
                        help="train on video-like copies of the shots (for input from our videos)")
    parser.add_argument("--copies", type=int, default=2, help="video-like copies per shot")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    set_seed()
    output = args.output or (VIDEO_MODEL_PATH if args.video_like else DEFAULT_MODEL_PATH)

    shots_table = pd.read_parquet(args.data_dir / "processed" / "ft_shots.parquet")
    frames_table = pd.read_parquet(args.data_dir / "processed" / "ft_frames.parquet")
    trajectories = tables_to_trajectories(shots_table, frames_table)
    if args.video_like:
        from src.model.video_noise import degrade_all

        trajectories = degrade_all(trajectories, seed=TRAIN_NOISE_SEED, copies=args.copies)

    # 3-D features for the 3-D model; the 2-D model ignores the lateral columns.
    feature_table = build_feature_table(trajectories)
    start = time.perf_counter()
    classifier = FreeThrowClassifier().fit(feature_table)
    print(f"Trained on {len(trajectories)} free throws x {feature_table['obs_time'].nunique()} observation times "
          f"in {time.perf_counter() - start:.1f} s")
    for variant, model in classifier.models.items():
        print(f"  {variant}: {model.n_iter_} boosting iterations, {len(classifier.feature_lists[variant])} features")

    classifier.save(output)
    print(f"Saved -> {output}")


if __name__ == "__main__":
    main()
