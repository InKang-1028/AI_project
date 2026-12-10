"""
Experiments E1-E4 of the arrival classifier (src/model/arrival.py) on the NBA free throws,
plus the same model on our own session (result/shots.csv, written by run_model.py).

    E1  How much does phone-video noise move the measured arrival point at rim height?
    E2  How well does the arrival model call make / miss, against simple baselines?
    E3  Is one (side) camera enough? 2-D (front/back only) vs 3-D (+ left/right)
    E4  What decides a make? P(made) over the arrival point

Every shot is measured exactly as a shot from our videos (src/report/measure.py), on
video-like copies (src/model/video_noise.py: training copies and test copies with different
noise). Evaluation: 5-fold cross-validation grouped by game, so free throws from the same game
are never in both training and test data. Shots that hit the backboard are left out of every
score (their arrival point is cut off by the board, so it says nothing about make / miss);
they stay in the training data.

Usage:
    python scripts/run_experiments.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.constants import TEST_NOISE_SEED, TRAIN_NOISE_SEED  # noqa: E402
from src.common.seeding import set_seed  # noqa: E402
from src.common.trajectory import tables_to_trajectories  # noqa: E402
from src.model import plots  # noqa: E402
from src.model.arrival import FEATURES, ArrivalClassifier, arrival_features  # noqa: E402
from src.model.baselines import AlwaysMade, PhysicsRule, ShooterRate  # noqa: E402
from src.model.video_noise import degrade_all  # noqa: E402
from src.report.measure import measure_shot  # noqa: E402

NUM_FOLDS = 5
TRAIN_COPIES = 2


def arrival_table(trajectories, side_only=False):
    """One row per measurable shot: arrival features as run_model.py measures them, label, ids."""
    rows = []
    for trajectory in trajectories:
        measured = measure_shot(trajectory)
        if measured is None:
            continue
        values = measured[1]
        lateral = np.nan if side_only else values["lateral"]
        rows.append(dict(zip(FEATURES, arrival_features(values["depth"], lateral, values["entry_angle_deg"])),
                         lateral=lateral, backboard=values["backboard"], made=trajectory.made,
                         shot_id=trajectory.shot_id, game=trajectory.meta.get("game_id", ""),
                         shooter_id=trajectory.meta.get("shooter_id", -1)))
    return pd.DataFrame(rows).dropna(subset=FEATURES)


def metrics(made, score, called):
    return {"auc": roc_auc_score(made, score), "accuracy": float(np.mean(called == made)),
            "balanced_accuracy": balanced_accuracy_score(made, called)}


# ---------------------------------------------------------------------------
def run_e1(trajectories, test_copies, output_dir):
    """
    Arrival point measured on a video-like copy vs on the clean NBA tracking of the same shot
    (both: parabola through the flight before the rim, src/report/measure.py): how much the
    measurement noise of phone videos moves it.
    """
    rows = []
    for copy, original in zip(test_copies, trajectories):
        measured, truth = measure_shot(copy), measure_shot(original)
        if measured is None or truth is None or measured[1]["backboard"] or truth[1]["backboard"]:
            continue
        error_depth = measured[1]["depth"] - truth[1]["depth"]
        error_lateral = measured[1]["lateral"] - truth[1]["lateral"]
        rows.append({"shot_id": original.shot_id, "error_depth_cm": 100 * error_depth,
                     "error_lateral_cm": 100 * error_lateral, "error_cm": 100 * np.hypot(error_depth, error_lateral)})
    errors = pd.DataFrame(rows).dropna()
    errors.to_csv(output_dir / "e1_arrival_error.csv", index=False)
    plots.plot_arrival_error(errors, output_dir / "e1_arrival_error.png")
    return errors[["error_cm", "error_depth_cm", "error_lateral_cm"]].abs().median()


def cross_validate(train_table, test_table):
    """Out-of-fold P(made) of the arrival model + baseline scores, grouped by game."""
    out = test_table.copy()
    for column in ("arrival_model", "physics_rule", "shooter_rate", "always_made"):
        out[column] = np.nan
    games = test_table["game"].unique()
    for train_games_index, test_games_index in GroupKFold(NUM_FOLDS).split(games, groups=games):
        train_games, test_games = set(games[train_games_index]), set(games[test_games_index])
        train = train_table[train_table["game"].isin(train_games)]
        test_rows = test_table["game"].isin(test_games).to_numpy()
        test = test_table[test_rows]
        out.loc[test_rows, "arrival_model"] = ArrivalClassifier().fit(train).probabilities(test)
        for baseline in (PhysicsRule(), ShooterRate(), AlwaysMade()):
            out.loc[test_rows, baseline.name] = baseline.fit(train).score(test)
    return out


def run_e2(predictions, output_dir):
    predictions = predictions[~predictions["backboard"]]
    made = predictions["made"].to_numpy()
    called = {"arrival_model": predictions["arrival_model"].to_numpy() >= 0.5,
              "physics_rule": PhysicsRule().predict(predictions),
              "shooter_rate": predictions["shooter_rate"].to_numpy() >= 0.5,
              "always_made": np.ones(len(predictions), dtype=bool)}
    rows = []
    for method, calls in called.items():
        row = {"method": method, **metrics(made, predictions[method].to_numpy(), calls)}
        if method == "always_made":
            row["auc"] = np.nan                         # a constant score has no ranking
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "e2_performance.csv", index=False)
    plots.plot_performance(table, output_dir / "e2_performance.png")
    return table


def session_table(side_only=False):
    """Our session as measured by run_model.py (result/shots.csv), backboard shots left out, or None."""
    path = REPO_ROOT / "result" / "shots.csv"
    if not path.exists():
        return None
    shots = pd.read_csv(path)
    shots = shots[(shots["made"] >= 0) & ~shots["backboard"].astype(bool)]
    lateral = np.full(len(shots), np.nan) if side_only else shots["lateral"].to_numpy()
    features = [arrival_features(d, l, e) for d, l, e in zip(shots["depth"], lateral, shots["entry_angle_deg"])]
    return pd.DataFrame(features, columns=FEATURES).assign(backboard=shots["backboard"].to_numpy(),
                                                          made=shots["made"].to_numpy())


def run_e3(trajectories, train_copies, test_copies, output_dir):
    rows = []
    for cameras, side_only in (("2-D (side only)", True), ("3-D (side + behind)", False)):
        train = arrival_table(train_copies, side_only)
        test = arrival_table(test_copies, side_only)
        predictions = cross_validate(train, test)
        scored = predictions[~predictions["backboard"]]
        rows.append({"data": "NBA (held-out games)", "cameras": cameras,
                     "auc": roc_auc_score(scored["made"], scored["arrival_model"])})
        session = session_table(side_only)
        if session is not None:
            model = ArrivalClassifier().fit(train)
            rows.append({"data": f"Our session ({len(session)} shots)", "cameras": cameras,
                         "auc": roc_auc_score(session["made"], model.probabilities(session))})
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "e3_2d_vs_3d.csv", index=False)
    plots.plot_2d_vs_3d(table, output_dir / "e3_2d_vs_3d.png")
    return table


def run_e4(train_table, output_dir):
    model = ArrivalClassifier().fit(train_table)
    entry_angle = float(train_table.loc[train_table["made"] == 1, "entry_angle_deg"].median())
    lateral_cm = np.linspace(-45, 45, 91)
    depth_cm = np.linspace(-45, 45, 91)
    lateral_grid, depth_grid = np.meshgrid(lateral_cm, depth_cm)
    features = [arrival_features(d / 100, l / 100, entry_angle) for d, l in zip(depth_grid.ravel(), lateral_grid.ravel())]
    grid_table = pd.DataFrame(features, columns=FEATURES).assign(backboard=depth_grid.ravel() < -26)
    grid = model.probabilities(grid_table).reshape(depth_grid.shape)
    pd.DataFrame(grid, index=depth_cm, columns=lateral_cm).to_csv(output_dir / "e4_probability_map.csv")
    plots.plot_probability_map(grid, lateral_cm, depth_cm, entry_angle, output_dir / "e4_probability_map.png")
    return entry_angle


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
    train_copies = degrade_all(trajectories, seed=TRAIN_NOISE_SEED, copies=TRAIN_COPIES)
    test_copies = degrade_all(trajectories, seed=TEST_NOISE_SEED, copies=1)

    print("E1: arrival-point error ...")
    e1 = run_e1(trajectories, test_copies, args.results_dir)
    print(e1.round(1).to_string())

    print("E2: arrival model vs baselines (held-out games, video-like) ...")
    train_table, test_table = arrival_table(train_copies), arrival_table(test_copies)
    predictions = cross_validate(train_table, test_table)
    predictions.to_csv(args.results_dir / "oof_predictions.csv", index=False)
    e2 = run_e2(predictions, args.results_dir)
    print(e2.round(3).to_string(index=False))

    print("E3: 2-D vs 3-D ...")
    e3 = run_e3(trajectories, train_copies, test_copies, args.results_dir)
    print(e3.round(3).to_string(index=False))

    print("E4: P(made) over the arrival point ...")
    entry_angle = run_e4(train_table, args.results_dir)

    session = session_table()
    headline = {
        "free_throws": len(trajectories),
        "games": int(shots_table["game_id"].nunique()),
        "made_rate": float(shots_table["made"].mean()),
        "median_arrival_error_cm": float(e1["error_cm"]),
        "median_depth_error_cm": float(e1["error_depth_cm"]),
        "median_lateral_error_cm": float(e1["error_lateral_cm"]),
        "auc_arrival_model_nba": float(e2.set_index("method").loc["arrival_model", "auc"]),
        "accuracy_arrival_model_nba": float(e2.set_index("method").loc["arrival_model", "accuracy"]),
        "balanced_accuracy_arrival_model_nba": float(e2.set_index("method").loc["arrival_model", "balanced_accuracy"]),
        "balanced_accuracy_physics_rule_nba": float(e2.set_index("method").loc["physics_rule", "balanced_accuracy"]),
        "balanced_accuracy_shooter_rate_nba": float(e2.set_index("method").loc["shooter_rate", "balanced_accuracy"]),
        "auc_physics_rule_nba": float(e2.set_index("method").loc["physics_rule", "auc"]),
        "auc_shooter_rate_nba": float(e2.set_index("method").loc["shooter_rate", "auc"]),
        "accuracy_always_made_nba": float(e2.set_index("method").loc["always_made", "accuracy"]),
        "e4_entry_angle_deg": entry_angle,
    }
    if session is not None:
        model = ArrivalClassifier().fit(train_table)
        probability = model.probabilities(session)
        headline.update(shots_our_session=len(session), auc_our_session=roc_auc_score(session["made"], probability),
                        accuracy_our_session=float(np.mean((probability >= 0.5) == session["made"])))
    pd.Series(headline).to_csv(args.results_dir / "headline.csv", header=["value"])
    print("\nHeadline numbers")
    for key, value in headline.items():
        print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")


if __name__ == "__main__":
    main()
