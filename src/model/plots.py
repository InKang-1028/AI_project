"""
Experiment figures E1-E4 (scripts/run_experiments.py): crossing-point error,
accuracy over time, 2-D vs 3-D, feature importance.

Colors follow a fixed categorical order so a method keeps its color in every
figure; baselines are drawn as gray dashed lines.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.constants import RIM_HEIGHT_M, RIM_RADIUS_M  # noqa: E402
from src.common.style import BASELINE_GRAY, GRID, MADE_COLOR, MISSED_COLOR, TEXT_PRIMARY, TEXT_SECONDARY  # noqa: E402

METHOD_STYLE = {
    "gbm_3d": {"label": "Gradient boosting (3-D)", "color": "#257de0", "linestyle": "-"},
    "physics_rule": {"label": "Physics rule", "color": "#f47230", "linestyle": "-"},
    "gbm_2d": {"label": "Gradient boosting (2-D, side camera)", "color": "#00b894", "linestyle": "-"},
    "shooter_rate": {"label": "Shooter FT% only", "color": BASELINE_GRAY, "linestyle": "--"},
    "always_made": {"label": "Always 'made'", "color": BASELINE_GRAY, "linestyle": ":"},
}

METRIC_LABELS = {
    "auc": "AUC",
    "balanced_accuracy": "Balanced accuracy",
    "miss_recall": "Missed free throws caught (recall)",
}


def _style_axes(axes):
    axes.grid(True, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(TEXT_SECONDARY)
    axes.tick_params(colors=TEXT_SECONDARY)
    axes.xaxis.label.set_color(TEXT_PRIMARY)
    axes.yaxis.label.set_color(TEXT_PRIMARY)


# ---------------------------------------------------------------------------
# Experiment figures
# ---------------------------------------------------------------------------
def plot_position_error(summary, output_path):
    """E1: median crossing-point error vs observation time."""
    figure, axes = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    axes.plot(summary["obs_time"], summary["median_error_cm"], color=MADE_COLOR, linewidth=2,
              marker="o", markersize=5, label="Median error")
    axes.fill_between(summary["obs_time"], 0, summary["p75_error_cm"], color=MADE_COLOR, alpha=0.12,
                      label="0 - 75th percentile")
    axes.axhline(100 * (RIM_RADIUS_M - 0.12), color=BASELINE_GRAY, linestyle="--", linewidth=1.5)
    axes.text(summary["obs_time"].iloc[0], 100 * (RIM_RADIUS_M - 0.12) + 1.5, "clean-entry margin (~11 cm)",
              ha="left", va="bottom", color=TEXT_SECONDARY, fontsize=8)
    axes.set_xlabel("Time after release (s)")
    axes.set_ylabel("Crossing-point error (cm)")
    axes.set_title("E1  Where will the ball cross rim height?", loc="left", color=TEXT_PRIMARY, fontsize=11)
    axes.set_ylim(bottom=0)
    axes.legend(frameon=False, fontsize=8)
    _style_axes(axes)
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def plot_performance_curves(curves, output_path, methods, metrics=("auc", "balanced_accuracy", "miss_recall")):
    """E2/E3: metric vs observation time, one panel per metric."""
    figure, axes_list = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.8), dpi=150)
    for axes, metric in zip(np.atleast_1d(axes_list), metrics):
        for method in methods:
            data = curves[curves["method"] == method].sort_values("obs_time")
            style = METHOD_STYLE[method]
            axes.plot(data["obs_time"], data[metric], color=style["color"], linestyle=style["linestyle"],
                      linewidth=2, marker="o" if style["linestyle"] == "-" else None, markersize=4,
                      label=style["label"])
        axes.set_xlabel("Time after release (s)")
        axes.set_title(METRIC_LABELS[metric], loc="left", color=TEXT_PRIMARY, fontsize=10)
        axes.set_ylim(0.0 if metric == "miss_recall" else 0.4, 1.0)
        _style_axes(axes)
    np.atleast_1d(axes_list)[0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


FEATURE_LABELS = {
    "obs_time": "observation time",
    "num_frames": "frames seen",
    "release_height": "release height",
    "release_along": "release distance",
    "release_speed": "release speed",
    "launch_angle_deg": "launch angle",
    "apex_height": "predicted apex",
    "entry_along": "crossing: short/long",
    "entry_angle_deg": "entry angle",
    "entry_time": "time to rim",
    "fit_rmse": "fit residual",
    "lateral_angle_deg": "left/right angle",
    "entry_lateral": "crossing: left/right",
    "entry_distance": "crossing: distance",
}


def plot_feature_importance(table, output_path):
    """E4: permutation importance, one panel per observation time."""
    obs_times = sorted(table["obs_time"].unique())
    figure, axes_list = plt.subplots(1, len(obs_times), figsize=(5.0 * len(obs_times), 4.6), dpi=150, sharex=True)
    for axes, obs_time in zip(np.atleast_1d(axes_list), obs_times):
        data = table[table["obs_time"] == obs_time].sort_values("auc_drop")
        labels = [FEATURE_LABELS.get(name, name) for name in data["feature"]]
        axes.barh(labels, data["auc_drop"], xerr=data["auc_drop_std"], color=MADE_COLOR, height=0.6,
                  error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1})
        axes.axvline(0, color=TEXT_SECONDARY, linewidth=1)
        axes.set_title(f"{obs_time:.2f} s after release", loc="left", color=TEXT_PRIMARY, fontsize=10)
        axes.set_xlabel("AUC drop when shuffled")
        _style_axes(axes)
        axes.grid(axis="y", visible=False)
    figure.suptitle("E4  What decides a make?", x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=11)
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)




def plot_side_view(axes, trajectory, obs_time=None, title=None):
    """Side view (along vs height) of one trajectory with the rim drawn."""
    flight = trajectory.after_release()
    axes.plot(flight.along, flight.height, color=TEXT_SECONDARY, linewidth=1, marker="o", markersize=2)
    if obs_time is not None:
        seen = flight.t <= obs_time
        axes.plot(flight.along[seen], flight.height[seen], color=MADE_COLOR, linewidth=2, marker="o", markersize=3)
    axes.plot([-RIM_RADIUS_M, RIM_RADIUS_M], [RIM_HEIGHT_M, RIM_HEIGHT_M], color=MISSED_COLOR, linewidth=3)
    axes.plot([-RIM_RADIUS_M - 0.15] * 2, [RIM_HEIGHT_M - 0.15, RIM_HEIGHT_M + 1.07], color=TEXT_PRIMARY, linewidth=2)
    axes.set_xlim(4.6, -0.8)
    axes.set_ylim(2.0, 5.0)
    axes.set_aspect("equal")
    if title:
        axes.set_title(title, loc="left", fontsize=9, color=TEXT_PRIMARY)
    _style_axes(axes)


def plot_failure_cases(trajectories, probabilities, obs_time, output_path):
    """E5: most confident mistakes (side view)."""
    columns = 3
    rows = int(np.ceil(len(trajectories) / columns))
    figure, axes_list = plt.subplots(rows, columns, figsize=(4.2 * columns, 2.9 * rows), dpi=150)
    for axes, trajectory, probability in zip(np.ravel(axes_list), trajectories, probabilities):
        outcome = "made" if trajectory.made == 1 else "missed"
        plot_side_view(axes, trajectory, obs_time, f"actual: {outcome}   P(made) = {probability:.2f}")
    for axes in np.ravel(axes_list)[len(trajectories):]:
        axes.axis("off")
    figure.suptitle(f"E5  Most confident mistakes (blue = frames seen, {obs_time:.2f} s)", x=0.01, ha="left",
                    color=TEXT_PRIMARY, fontsize=11)
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


# ---------------------------------------------------------------------------
