"""
Report figures (Korean labels): where the ball came down, the arcs, the session flow.
"""

from pathlib import Path

import numpy as np

from src.common.constants import RIM_HEIGHT_M
from src.model.ballistics import evaluate_ballistic, rim_crossing_time


FIGURE_TEXT = {"band": "성공한 NBA 자유투 (가운데 50 %)", "made": "성공", "missed": "실패", "unknown": "모름",
           "lateral_axis": "림 높이에서 좌우 (cm): +왼쪽 / -오른쪽", "not_measured": " - 측정 안 됨",
           "depth_axis": "림 높이에서 앞뒤 (cm)\n+짧음 / -김", "top_title": "공이 떨어진 위치 (슈터 시점)",
           "apex_band": "성공한 NBA 자유투의 최고점 (가운데 50 %)", "distance": "림 중심까지 거리 (m)",
           "height": "높이 (m)", "arcs_title": "내 슛 궤적 (포물선 맞춤)",
           "flow_depth": "앞뒤 (cm)\n+짧음 / -김", "flow_lateral": "좌우 (cm)\n+왼쪽 / -오른쪽",
           "flow_x": "슛 순서 (회색 띠: 성공한 NBA 자유투 가운데 50 %)", "flow_title": "세션 흐름: 슛마다 떨어진 위치"}

def plot_report_figures(report, shots, reference, output_dir):
    """Rim top view, side view of the arcs, session flow (Korean labels). Returns file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.common.constants import RIM_RADIUS_M
    from src.common.style import GRID, MADE_COLOR, MISSED_COLOR, TEXT_SECONDARY

    text = FIGURE_TEXT
    use_korean_font(plt)

    output_dir = Path(output_dir)
    table = report["shot_table"]
    targets = reference["made_percentiles"]
    names = []

    # (a) Where the ball came down at rim height (top view of the rim).
    figure, axis = plt.subplots(figsize=(5.2, 5.2))
    axis.add_patch(plt.Circle((0, 0), RIM_RADIUS_M * 100, fill=False, color=TEXT_SECONDARY, lw=2))
    band_depth = (targets["depth"]["p25"] * 100, targets["depth"]["p75"] * 100)
    band_lateral = (targets["lateral"]["p25"] * 100, targets["lateral"]["p75"] * 100)
    axis.add_patch(plt.Rectangle((band_lateral[0], band_depth[0]), band_lateral[1] - band_lateral[0],
                                 band_depth[1] - band_depth[0], color=GRID, zorder=0,
                                 label=text["band"]))
    lateral = table["lateral"].fillna(0.0) * 100
    for outcome, color, marker, label in [(1, MADE_COLOR, "o", text["made"]), (0, MISSED_COLOR, "X", text["missed"]),
                                          (-1, TEXT_SECONDARY, "s", text["unknown"])]:
        rows = table["made"] == outcome
        if rows.any():
            axis.scatter(lateral[rows], table.loc[rows, "depth"] * 100, s=60, color=color, marker=marker,
                         edgecolor="white", linewidth=1.5, label=label, zorder=3)
    limit = max(40, float(np.nanmax(np.abs(np.r_[table["depth"] * 100, lateral]))) + 8)
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
             xlabel=text["lateral_axis"] + ("" if report["has_lateral"] else text["not_measured"]),
             ylabel=text["depth_axis"])
    axis.invert_xaxis()                             # as seen by the shooter: their left on the left
    axis.axhline(0, color=GRID, lw=1, zorder=1)
    axis.axvline(0, color=GRID, lw=1, zorder=1)
    axis.set_title(text["top_title"], loc="left")
    axis.legend(loc="upper right", fontsize=8, frameon=False)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    figure.tight_layout()
    names.append("rim_top_view.png")
    figure.savefig(output_dir / names[-1], dpi=150)
    plt.close(figure)

    # (b) Side view of the fitted arcs.
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    for shot in shots:
        entry_time = rim_crossing_time(shot.params)
        end = entry_time + 0.05 if np.isfinite(entry_time) else 1.0
        times = np.linspace(0, end, 80)
        along, _, height = evaluate_ballistic(shot.params, times)
        color = {1: MADE_COLOR, 0: MISSED_COLOR}.get(shot.made, TEXT_SECONDARY)
        axis.plot(along, height, color=color, lw=1.6, alpha=0.8)
    axis.plot([-RIM_RADIUS_M, RIM_RADIUS_M], [RIM_HEIGHT_M] * 2, color=TEXT_SECONDARY, lw=4, solid_capstyle="round")
    axis.axhspan(targets["apex_height"]["p25"], targets["apex_height"]["p75"], color=GRID, zorder=0,
                 label=text["apex_band"])
    axis.plot([], [], color=MADE_COLOR, label=text["made"])
    axis.plot([], [], color=MISSED_COLOR, label=text["missed"])
    axis.invert_xaxis()
    axis.set(xlabel=text["distance"], ylabel=text["height"])
    axis.set_title(text["arcs_title"], loc="left")
    axis.legend(loc="lower right", fontsize=8, frameon=False)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    figure.tight_layout()
    names.append("arcs_side_view.png")
    figure.savefig(output_dir / names[-1], dpi=150)
    plt.close(figure)

    # (c) Session flow: where each shot came down, in shooting order.
    rows = [("depth", text["flow_depth"])] + ([("lateral", text["flow_lateral"])] if report["has_lateral"] else [])
    figure, axes = plt.subplots(len(rows), 1, figsize=(7.5, 2.2 * len(rows) + 0.6), sharex=True, squeeze=False)
    order = np.arange(1, len(table) + 1)
    for axis, (quantity, label) in zip(axes[:, 0], rows):
        band = targets[quantity]
        axis.axhspan(band["p25"] * 100, band["p75"] * 100, color=GRID, zorder=0)
        axis.axhline(0, color=TEXT_SECONDARY, lw=0.8)
        values = table[quantity] * 100
        axis.plot(order, values, color=TEXT_SECONDARY, lw=0.8, alpha=0.6, zorder=1)
        for outcome, color, marker in [(1, MADE_COLOR, "o"), (0, MISSED_COLOR, "X"), (-1, TEXT_SECONDARY, "s")]:
            chosen = (table["made"] == outcome).to_numpy()
            axis.scatter(order[chosen], values[chosen], color=color, marker=marker, s=40, edgecolor="white",
                         linewidth=1, zorder=3)
        axis.set_ylabel(label)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[-1, 0].set_xlabel(text["flow_x"])
    axes[0, 0].set_title(text["flow_title"], loc="left")
    figure.tight_layout()
    names.append("session_flow.png")
    figure.savefig(output_dir / names[-1], dpi=150)
    plt.close(figure)
    return names

KOREAN_FONTS = ["NanumGothic", "NanumBarunGothic", "AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic",
                "Noto Sans CJK KR", "Noto Sans KR"]

def use_korean_font(plt):
    """First installed Korean font for the figure text (Linux / macOS / Windows); the minus sign kept ASCII."""
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in KOREAN_FONTS:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
