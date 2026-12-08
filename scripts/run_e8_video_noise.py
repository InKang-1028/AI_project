"""
E8: does the classifier survive video-like input, and does training on
video-like copies of the NBA shots help?

For every fold of GroupKFold(5) by game:
    train "clean"  : the NBA trajectories as recorded (current model)
    train "video"  : two video-like copies of each NBA trajectory (src/video_noise.py)
    test           : the held-out games, clean and as one video-like copy
Both the 3-D (side + behind camera) and the 2-D (side only) model are run.

Output:
    results/e8_video_noise.csv   AUC / balanced accuracy per obs time, train x test x variant
    results/e8_video_noise.png
Usage:
    python scripts/run_e8_video_noise.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.features import build_feature_table, feature_names  # noqa: E402
from src.ft_classifier import DECISION_THRESHOLD, make_model  # noqa: E402
from src.trajectory import tables_to_trajectories  # noqa: E402
from src.video_noise import degrade_all  # noqa: E402

NUM_FOLDS = 5


def features(trajectories, label):
    start = time.perf_counter()
    table = build_feature_table(trajectories)
    print(f"  {label}: {len(table)} rows in {time.perf_counter() - start:.0f} s")
    return table


def evaluate(train_sets, test_sets, games):
    """Out-of-fold probabilities for every (train set, test set, variant)."""
    predictions = []
    folds = GroupKFold(n_splits=NUM_FOLDS)
    unique_games = np.array(sorted(games))
    for fold, (_, test_index) in enumerate(folds.split(unique_games, groups=unique_games)):
        test_games = set(unique_games[test_index])
        for train_name, train_table in train_sets.items():
            train = train_table[~train_table["game_id"].isin(test_games)]
            for variant in ("3d", "2d"):
                names = feature_names(use_lateral=(variant == "3d"))
                model = make_model(fold).fit(train[names].to_numpy(), train["made"].to_numpy())
                for test_name, test_table in test_sets.items():
                    test = test_table[test_table["game_id"].isin(test_games)]
                    predictions.append(test[["shot_id", "obs_time", "made"]].assign(
                        probability=model.predict_proba(test[names].to_numpy())[:, 1],
                        train=train_name, test=test_name, variant=variant))
        print(f"  fold {fold + 1}/{NUM_FOLDS} done")
    return pd.concat(predictions, ignore_index=True)


def summarize(predictions):
    rows = []
    for (train, test, variant, obs_time), group in predictions.groupby(["train", "test", "variant", "obs_time"]):
        rows.append({"train": train, "test": test, "variant": variant, "obs_time": obs_time,
                     "auc": roc_auc_score(group["made"], group["probability"]),
                     "balanced_accuracy": balanced_accuracy_score(group["made"],
                                                                  group["probability"] >= DECISION_THRESHOLD)})
    return pd.DataFrame(rows)


def plot(summary, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.visualize import BASELINE_GRAY, GRID, METHOD_STYLE

    blue, orange = METHOD_STYLE["gbm_3d"]["color"], METHOD_STYLE["physics_rule"]["color"]
    lines = [("clean", "clean", BASELINE_GRAY, "--", "trained clean, tested clean (NBA as recorded)"),
             ("clean", "video", orange, "-", "trained clean, tested video-like (today's model on video)"),
             ("video", "video", blue, "-", "trained video-like, tested video-like")]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, variant, title in zip(axes, ("3d", "2d"), ("3-D (side + behind camera)", "2-D (side camera only)")):
        for train, test, color, style, label in lines:
            rows = summary[(summary["train"] == train) & (summary["test"] == test) & (summary["variant"] == variant)]
            axis.plot(rows["obs_time"], rows["auc"], color=color, linestyle=style, lw=2, label=label)
        axis.set_title(title, loc="left")
        axis.set_xlabel("seconds after release")
        axis.grid(color=GRID)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("AUC (held-out games)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()

    trajectories = tables_to_trajectories(pd.read_parquet(args.data_dir / "ft_shots.parquet"),
                                          pd.read_parquet(args.data_dir / "ft_frames.parquet"))
    print(f"{len(trajectories)} NBA free throws")
    clean = features(trajectories, "clean")
    video_train = features(degrade_all(trajectories, seed=1, copies=2), "video-like x2 (train)")
    video_test = features(degrade_all(trajectories, seed=2, copies=1), "video-like (test)")

    predictions = evaluate({"clean": clean, "video": video_train}, {"clean": clean, "video": video_test},
                           games=set(clean["game_id"]))
    summary = summarize(predictions)
    summary.to_csv(args.results_dir / "e8_video_noise.csv", index=False)
    plot(summary, args.results_dir / "e8_video_noise.png")

    table = summary[np.isclose(summary["obs_time"], 0.4) | np.isclose(summary["obs_time"], 0.8)]
    print(table.pivot_table(index=["variant", "train", "test"], columns="obs_time", values="auc").round(3))
    print(f"Saved -> {args.results_dir / 'e8_video_noise.csv'}")


if __name__ == "__main__":
    main()
