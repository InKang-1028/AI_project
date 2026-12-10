"""
Experiment figures E1-E4 (scripts/run_experiments.py). Sized for a small panel of a slide:
few elements, large text. Made = blue, missed / errors = orange, baselines = gray.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.constants import RIM_RADIUS_M  # noqa: E402
from src.common.style import BASELINE_GRAY, GRID, MADE_COLOR, MISSED_COLOR, TEXT_PRIMARY, TEXT_SECONDARY  # noqa: E402

FIGSIZE = (5.2, 2.75)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 10.5, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "legend.fontsize": 9.5, "savefig.dpi": 220,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.04})

METHOD_LABELS = {"arrival_model": "Arrival model", "physics_rule": "Physics rule\n(< 11 cm)",
                 "shooter_rate": "Shooter FT %", "always_made": "Always made"}


def _style(axes):
    axes.grid(True, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(TEXT_SECONDARY)
    axes.tick_params(colors=TEXT_SECONDARY)


def plot_arrival_error(errors, output_path):
    """E1: how far phone-video noise moves the measured arrival point (front/back, left/right)."""
    figure, axes = plt.subplots(figsize=FIGSIZE)
    bins = np.arange(-25, 25.5, 1.0)
    for column, color, label in (("error_depth_cm", MADE_COLOR, "front/back"), ("error_lateral_cm", MISSED_COLOR, "left/right")):
        values = errors[column].clip(-25, 25)
        axes.hist(values, bins=bins, color=color, alpha=0.55,
                  label=f"{label} (median |error| {errors[column].abs().median():.1f} cm)")
    margin = 100 * (RIM_RADIUS_M - 0.12)
    for sign in (-1, 1):
        axes.axvline(sign * margin, color=BASELINE_GRAY, linestyle="--", linewidth=1.2)
    axes.text(margin + 0.6, axes.get_ylim()[1] * 0.95, "clean-entry\nmargin 11 cm", color=TEXT_SECONDARY,
              fontsize=9, va="top")
    axes.set_xlabel("Arrival point: video-like minus NBA tracking (cm)")
    axes.set_ylabel("Shots")
    axes.legend(frameon=False, loc="upper left", fontsize=8.5)
    _style(axes)
    figure.savefig(output_path)
    plt.close(figure)


def plot_performance(table, output_path):
    """E2: AUC and balanced accuracy (made and missed shots weighted equally: NBA is 77 % made)."""
    figure, axes = plt.subplots(figsize=FIGSIZE)
    methods = list(table["method"])
    x = np.arange(len(methods))
    for offset, metric, color, label in ((-0.2, "auc", MADE_COLOR, "AUC"), (0.2, "balanced_accuracy", MISSED_COLOR, "Balanced accuracy")):
        values = table[metric].to_numpy(dtype=float)
        bars = axes.bar(x + offset, np.nan_to_num(values), width=0.38, color=color, label=label)
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                axes.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.2f}", ha="center",
                          fontsize=9, color=TEXT_PRIMARY)
    axes.axhline(0.5, color=BASELINE_GRAY, linestyle=":", linewidth=1)
    axes.set_xticks(x, [METHOD_LABELS.get(method, method) for method in methods])
    axes.set_ylim(0.4, 1.0)
    axes.legend(frameon=False, ncol=2, loc="upper right")
    _style(axes)
    axes.grid(axis="x", visible=False)
    figure.savefig(output_path)
    plt.close(figure)


def plot_2d_vs_3d(table, output_path):
    """E3: side camera only (front/back) vs two cameras (front/back + left/right)."""
    figure, axes = plt.subplots(figsize=FIGSIZE)
    groups = list(dict.fromkeys(table["data"]))
    x = np.arange(len(groups))
    for offset, cameras, color in ((-0.2, "2-D (side only)", BASELINE_GRAY), (0.2, "3-D (side + behind)", MADE_COLOR)):
        values = [float(table[(table["data"] == group) & (table["cameras"] == cameras)]["auc"].iloc[0]) for group in groups]
        bars = axes.bar(x + offset, values, width=0.38, color=color, label=cameras)
        for bar, value in zip(bars, values):
            axes.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.2f}", ha="center", fontsize=9.5,
                      color=TEXT_PRIMARY)
    axes.set_xticks(x, groups)
    axes.set_ylabel("AUC")
    axes.set_ylim(0.5, 1.05)
    axes.legend(frameon=False, ncol=2, loc="upper left")
    _style(axes)
    axes.grid(axis="x", visible=False)
    figure.savefig(output_path)
    plt.close(figure)


def plot_probability_map(grid, lateral_cm, depth_cm, entry_angle_deg, output_path):
    """E4: P(made) over the arrival point (shooter's view), at a typical entry angle."""
    figure, axes = plt.subplots(figsize=(3.3, 2.95))
    image = axes.pcolormesh(lateral_cm, depth_cm, grid, cmap="Blues", vmin=0, vmax=1, shading="auto")
    contour = axes.contour(lateral_cm, depth_cm, grid, levels=[0.5], colors=[MISSED_COLOR], linewidths=1.6)
    axes.clabel(contour, fmt={0.5: "P = 0.5"}, fontsize=8.5)
    angle = np.linspace(0, 2 * np.pi, 200)
    axes.plot(100 * RIM_RADIUS_M * np.cos(angle), 100 * RIM_RADIUS_M * np.sin(angle), color=TEXT_PRIMARY, linewidth=1.4)
    axes.set_aspect("equal")
    axes.set_xlim(lateral_cm.max(), lateral_cm.min())                 # shooter's view: left on the left
    axes.set_xlabel("left / right (cm)")
    axes.set_ylabel("+ short / - long (cm)")
    colorbar = figure.colorbar(image, ax=axes, fraction=0.046, pad=0.03)
    colorbar.set_label("P(made)")
    axes.set_title(f"entry angle {entry_angle_deg:.0f}°, rim drawn", fontsize=9.5, color=TEXT_SECONDARY)
    figure.savefig(output_path)
    plt.close(figure)
