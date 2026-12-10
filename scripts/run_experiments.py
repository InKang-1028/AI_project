"""
Run experiments E1-E5 on the NBA free-throw dataset and save figures + CSVs
into experiments/.

    E1  How accurately does the parabola predict the rim-plane crossing point?
    E2  How soon after release does the classifier know the outcome?
    E3  Is one (side) camera enough? 2-D vs 3-D features
    E4  What decides a make? permutation feature importance
    E5  Where does it fail? error breakdown + failure-case plots

Evaluation uses 5-fold cross-validation grouped by game, so free throws from
the same game are never in both training and test data.

Usage:
    python scripts/run_experiments.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.model.baselines import AlwaysMade, PhysicsRule, ShooterRate  # noqa: E402
from src.model.features import (  # noqa: E402
    OBSERVATION_TIMES_S,
    build_feature_table,
    evaluate_ballistic,
    extract_features,
    feature_names,
    fit_ballistic,
    rim_crossing_time,
)
from src.common.constants import SEED  # noqa: E402
from src.model.ft_classifier import DECISION_THRESHOLD, make_model  # noqa: E402
from src.common.seeding import set_seed  # noqa: E402
from src.common.trajectory import tables_to_trajectories  # noqa: E402
from src.model import plots  # noqa: E402

NUM_FOLDS = 5
# Frames with along >= this are surely before any rim contact
# (rim radius 0.23 m + ball radius 0.12 m).
CONTACT_FREE_ALONG_M = 0.35


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def reference_crossing(trajectory):
    """
    'Ground-truth' rim-plane crossing: a parabola fitted to every frame from
    release until just before the ball can touch the rim.
    """
    flight = trajectory.after_release()
    # Use only the contiguous frames before the ball first gets near the rim:
    # a ball bouncing back out would otherwise re-enter the "far" zone.
    near_rim = np.flatnonzero(flight.along < CONTACT_FREE_ALONG_M)
    last_frame = near_rim[0] if len(near_rim) else len(flight.t)
    keep = np.arange(len(flight.t)) < last_frame
    if keep.sum() < 5:
        return None
    params, _ = fit_ballistic(flight.t[keep], flight.along[keep], flight.lateral[keep], flight.height[keep])
    crossing_time = rim_crossing_time(params)
    if not np.isfinite(crossing_time):
        return None
    along, lateral, _ = evaluate_ballistic(params, np.array([crossing_time]))
    return float(along[0]), float(lateral[0])


def classification_metrics(labels, probabilities):
    """AUC, balanced accuracy, accuracy, F1 and miss recall at the 0.5 threshold."""
    predictions = probabilities >= DECISION_THRESHOLD
    labels = np.asarray(labels).astype(int)
    auc = roc_auc_score(labels, probabilities) if len(np.unique(probabilities)) > 1 else 0.5
    return {
        "auc": auc,
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "accuracy": float(np.mean(predictions == labels)),
        "f1_made": f1_score(labels, predictions, zero_division=0),
        "miss_recall": recall_score(1 - labels, ~predictions, zero_division=0),
    }


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def run_e1(trajectories, results_dir):
    """E1: crossing-point error (cm) of the parabola vs observation time."""
    rows = []
    for trajectory in trajectories:
        reference = reference_crossing(trajectory)
        if reference is None:
            continue
        for obs_time in OBSERVATION_TIMES_S:
            features = extract_features(trajectory, obs_time)
            if np.isfinite(features["entry_along"]):
                error_along = features["entry_along"] - reference[0]
                error_lateral = features["entry_lateral"] - reference[1]
                rows.append({"shot_id": trajectory.shot_id, "obs_time": obs_time,
                             "error_along_cm": 100 * error_along, "error_lateral_cm": 100 * error_lateral,
                             "error_cm": 100 * float(np.hypot(error_along, error_lateral))})
    errors = pd.DataFrame(rows)
    summary = errors.groupby("obs_time").agg(
        median_error_cm=("error_cm", "median"),
        p75_error_cm=("error_cm", lambda values: values.quantile(0.75)),
        median_abs_along_cm=("error_along_cm", lambda values: values.abs().median()),
        median_abs_lateral_cm=("error_lateral_cm", lambda values: values.abs().median()),
        shots=("shot_id", "nunique"),
    ).reset_index()
    summary.to_csv(results_dir / "e1_position_error.csv", index=False)
    plots.plot_position_error(summary, results_dir / "e1_position_error.png")
    return summary


def cross_validated_predictions(feature_table, feature_table_2d):
    """Out-of-fold probabilities for every model / baseline."""
    predictions = feature_table[["shot_id", "game_id", "obs_time", "made"]].copy()
    for column in ("gbm_3d", "gbm_2d", "physics_rule", "physics_score", "shooter_rate", "always_made"):
        predictions[column] = np.nan

    folds = GroupKFold(n_splits=NUM_FOLDS)
    for fold_index, (train_rows, test_rows) in enumerate(folds.split(feature_table, groups=feature_table["game_id"])):
        train, test = feature_table.iloc[train_rows], feature_table.iloc[test_rows]
        train_2d, test_2d = feature_table_2d.iloc[train_rows], feature_table_2d.iloc[test_rows]

        model_3d = make_model(fold_index).fit(train[feature_names(True)].to_numpy(), train["made"].to_numpy())
        model_2d = make_model(fold_index).fit(train_2d[feature_names(False)].to_numpy(), train_2d["made"].to_numpy())
        predictions.iloc[test_rows, predictions.columns.get_loc("gbm_3d")] = model_3d.predict_proba(
            test[feature_names(True)].to_numpy())[:, 1]
        predictions.iloc[test_rows, predictions.columns.get_loc("gbm_2d")] = model_2d.predict_proba(
            test_2d[feature_names(False)].to_numpy())[:, 1]

        physics = PhysicsRule()
        predictions.iloc[test_rows, predictions.columns.get_loc("physics_rule")] = physics.predict_proba(test)
        predictions.iloc[test_rows, predictions.columns.get_loc("physics_score")] = physics.score(test)
        predictions.iloc[test_rows, predictions.columns.get_loc("shooter_rate")] = ShooterRate().fit(train).predict_proba(test)
        predictions.iloc[test_rows, predictions.columns.get_loc("always_made")] = AlwaysMade().predict_proba(test)
        print(f"  fold {fold_index + 1}/{NUM_FOLDS} done")
    return predictions


def run_e2_e3(predictions, results_dir):
    """E2 (performance vs time) and E3 (2-D vs 3-D) from out-of-fold predictions."""
    rows = []
    for obs_time, group in predictions.groupby("obs_time"):
        for method in ("gbm_3d", "gbm_2d", "physics_rule", "shooter_rate", "always_made"):
            metrics = classification_metrics(group["made"], group[method].to_numpy())
            if method == "physics_rule":   # AUC from the continuous distance score
                metrics["auc"] = roc_auc_score(group["made"], group["physics_score"])
            rows.append({"obs_time": obs_time, "method": method, **metrics})
    curves = pd.DataFrame(rows)
    curves.to_csv(results_dir / "e2_e3_performance_by_time.csv", index=False)
    plots.plot_performance_curves(curves, results_dir / "e2_performance_curve.png",
                                      methods=("gbm_3d", "physics_rule", "shooter_rate"))
    plots.plot_performance_curves(curves, results_dir / "e3_2d_vs_3d.png",
                                      methods=("gbm_3d", "gbm_2d", "shooter_rate"))
    return curves


def run_e4(feature_table, results_dir, obs_times=(0.36, 0.80)):
    """E4: permutation importance (drop in AUC) on a held-out set of games."""
    games = np.array(sorted(feature_table["game_id"].unique()))
    random = np.random.default_rng(SEED)
    test_games = set(random.choice(games, size=max(len(games) // 5, 1), replace=False))
    is_test = feature_table["game_id"].isin(test_games)
    names = feature_names(True)
    model = make_model().fit(feature_table.loc[~is_test, names].to_numpy(), feature_table.loc[~is_test, "made"].to_numpy())

    rows = []
    for obs_time in obs_times:
        test = feature_table[is_test & np.isclose(feature_table["obs_time"], obs_time)]
        importance = permutation_importance(model, test[names].to_numpy(), test["made"].to_numpy(),
                                            scoring="roc_auc", n_repeats=20, random_state=SEED)
        for name, mean, std in zip(names, importance.importances_mean, importance.importances_std):
            rows.append({"obs_time": obs_time, "feature": name, "auc_drop": mean, "auc_drop_std": std})
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "e4_feature_importance.csv", index=False)
    plots.plot_feature_importance(table, results_dir / "e4_feature_importance.png")
    return table


def run_e5(trajectories, predictions, feature_table, results_dir, obs_time=0.60):
    """E5: where does the 3-D model fail? Error rate by entry angle, by near-rim crossing, by shooter."""
    at_time = predictions[np.isclose(predictions["obs_time"], obs_time)].merge(
        feature_table[np.isclose(feature_table["obs_time"], obs_time)][["shot_id", "entry_angle_deg", "entry_distance"]],
        on="shot_id")
    at_time["predicted_made"] = at_time["gbm_3d"] >= DECISION_THRESHOLD
    at_time["error"] = at_time["predicted_made"] != at_time["made"].astype(bool)

    references = {t.shot_id: reference_crossing(t) for t in trajectories}
    at_time["reference_distance_cm"] = at_time["shot_id"].map(
        lambda shot_id: 100 * np.hypot(*references[shot_id]) if references.get(shot_id) else np.nan)

    breakdown = []
    for label, column, bins in (
        ("entry angle (deg)", "entry_angle_deg", [0, 38, 42, 46, 50, 90]),
        ("true crossing distance from rim center (cm)", "reference_distance_cm", [0, 10, 20, 30, 50, 1000]),
    ):
        binned = pd.cut(at_time[column], bins)
        for interval, group in at_time.groupby(binned, observed=True):
            breakdown.append({"factor": label, "bin": str(interval), "shots": len(group),
                              "error_rate": group["error"].mean(), "made_rate": group["made"].mean()})
    breakdown = pd.DataFrame(breakdown)
    breakdown.to_csv(results_dir / "e5_error_breakdown.csv", index=False)

    # Most confident mistakes -> failure-case figure.
    at_time["confidence_in_wrong"] = np.where(at_time["error"], np.abs(at_time["gbm_3d"] - 0.5), -1)
    worst = at_time.sort_values("confidence_in_wrong", ascending=False).head(6)
    by_id = {t.shot_id: t for t in trajectories}
    plots.plot_failure_cases([by_id[shot_id] for shot_id in worst["shot_id"]], worst["gbm_3d"].to_numpy(),
                                 obs_time, results_dir / "e5_failure_cases.png")
    worst.to_csv(results_dir / "e5_failure_cases.csv", index=False)
    return breakdown


def time_to_beat_baseline(curves, method="gbm_3d", baseline="shooter_rate", margin=0.05):
    """First observation time where `method` AUC exceeds the baseline AUC by `margin`."""
    pivot = curves.pivot(index="obs_time", columns="method", values="auc")
    better = pivot.index[(pivot[method] - pivot[baseline]) >= margin]
    return float(better[0]) if len(better) else np.nan


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "experiments")
    args = parser.parse_args()
    set_seed()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    shots_table = pd.read_parquet(args.data_dir / "processed" / "ft_shots.parquet")
    frames_table = pd.read_parquet(args.data_dir / "processed" / "ft_frames.parquet")
    trajectories = tables_to_trajectories(shots_table, frames_table)
    print(f"{len(trajectories)} free throws from {shots_table['game_id'].nunique()} games "
          f"(made rate {shots_table['made'].mean():.3f})")

    print("E1: crossing-point error ...")
    e1 = run_e1(trajectories, args.results_dir)

    print("Building features ...")
    feature_table = build_feature_table(trajectories)
    feature_table_2d = build_feature_table(trajectories, drop_lateral=True)

    print("E2/E3: cross-validated predictions ...")
    predictions = cross_validated_predictions(feature_table, feature_table_2d)
    predictions.to_csv(args.results_dir / "oof_predictions.csv", index=False)
    curves = run_e2_e3(predictions, args.results_dir)

    print("E4: feature importance ...")
    run_e4(feature_table, args.results_dir)

    print("E5: failure analysis ...")
    run_e5(trajectories, predictions, feature_table, args.results_dir)

    # --- headline numbers ---------------------------------------------------
    headline = {
        "free_throws": len(trajectories),
        "games": int(shots_table["game_id"].nunique()),
        "made_rate": float(shots_table["made"].mean()),
        "time_gbm3d_beats_shooter_rate_by_0.05_auc_s": time_to_beat_baseline(curves),
        "auc_gbm3d_at_0.80s": float(curves[(curves["method"] == "gbm_3d") & np.isclose(curves["obs_time"], 0.8)]["auc"].iloc[0]),
        "auc_gbm2d_at_0.80s": float(curves[(curves["method"] == "gbm_2d") & np.isclose(curves["obs_time"], 0.8)]["auc"].iloc[0]),
        "median_crossing_error_cm_at_0.36s": float(e1.loc[np.isclose(e1["obs_time"], 0.36), "median_error_cm"].iloc[0]),
    }
    pd.Series(headline).to_csv(args.results_dir / "headline.csv", header=["value"])
    print("\nHeadline numbers")
    for key, value in headline.items():
        print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")


if __name__ == "__main__":
    main()
