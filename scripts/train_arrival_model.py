"""
Train the arrival classifier used by run_model.py (src/model/arrival.py) and save it to
models/arrival_classifier.joblib: P(made) from where and how the ball reaches rim height.

NBA free throws only. Each shot gets video-like copies (src/model/video_noise.py: 30/60 fps,
missed frames, calibration and sync errors) and is then measured exactly as a shot from our
videos (src/report/measure.py), so the model learns from the same kind of numbers it is given.
Prints a game-level cross-validated AUC on the NBA shots.

Usage:
    python scripts/train_arrival_model.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.constants import TRAIN_NOISE_SEED  # noqa: E402
from src.common.seeding import set_seed  # noqa: E402
from src.common.trajectory import tables_to_trajectories  # noqa: E402
from src.model.arrival import FEATURES, MODEL_PATH, ArrivalClassifier, arrival_features  # noqa: E402
from src.model.video_noise import degrade_all  # noqa: E402
from src.report.measure import measure_shot  # noqa: E402


def arrival_table(trajectories):
    """One row per measurable shot: arrival features, made, game."""
    rows = []
    for trajectory in trajectories:
        measured = measure_shot(trajectory)
        if measured is None:
            continue
        values = measured[1]
        features = arrival_features(values["depth"], values["lateral"], values["entry_angle_deg"])
        rows.append(dict(zip(FEATURES, features), made=trajectory.made, game=trajectory.meta.get("game_id", "")))
    return pd.DataFrame(rows).dropna(subset=FEATURES)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--copies", type=int, default=2, help="video-like copies per shot")
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    set_seed()

    start = time.perf_counter()
    trajectories = tables_to_trajectories(pd.read_parquet(args.data_dir / "processed" / "ft_shots.parquet"),
                                          pd.read_parquet(args.data_dir / "processed" / "ft_frames.parquet"))
    table = arrival_table(degrade_all(trajectories, seed=TRAIN_NOISE_SEED, copies=args.copies))
    print(f"{len(trajectories)} NBA free throws -> {len(table)} measured video-like copies "
          f"({table['made'].mean():.0%} made)")

    out_of_fold = np.full(len(table), np.nan)
    for train, test in GroupKFold(5).split(table, groups=table["game"]):
        model = ArrivalClassifier().fit(table.iloc[train])
        out_of_fold[test] = model.model.predict_proba(table.iloc[test][FEATURES].to_numpy())[:, 1]
    print(f"game-level 5-fold CV AUC (learned part, without the sure-miss rule): "
          f"{roc_auc_score(table['made'], out_of_fold):.3f}")

    classifier = ArrivalClassifier().fit(table)
    classifier.save(args.output)
    print(f"saved -> {args.output}  ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
