"""
Figures and animations: experiment plots, court replay, video overlay.

Colors follow a fixed categorical order so a method keeps its color in every
figure; baselines are drawn as gray dashed lines.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pathlib import Path  # noqa: E402

from src.constants import RIM_HEIGHT_M, RIM_RADIUS_M  # noqa: E402

# --- Style --------------------------------------------------------------
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
BASELINE_GRAY = "#8c8c8c"
MADE_COLOR = "#257de0"     # categorical slot 1 (blue)
MISSED_COLOR = "#f47230"   # categorical slot 2 (orange)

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
# Video overlay (our own clips)
# ---------------------------------------------------------------------------
PERSON_BOX_BGR = (225, 225, 225)


def _bgr(hex_color):
    hex_color = hex_color.lstrip("#")
    red, green, blue = (int(hex_color[index:index + 2], 16) for index in (0, 2, 4))
    return (blue, green, red)


def _draw_label(frame, text, origin, scale=1.0, color=(255, 255, 255), background=(25, 25, 25)):
    import cv2

    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = origin
    cv2.rectangle(frame, (x - 8, y - height - 10), (x + width + 8, y + baseline + 4), background, -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def people_at(result, clock_s, tolerance_s=0.02):
    """Person boxes (display only) of the frame closest to `clock_s`."""
    if not getattr(result, "people", None):
        return []
    times = np.fromiter(result.people.keys(), dtype=float)
    nearest = times[np.argmin(np.abs(times - clock_s))]
    return result.people[nearest] if abs(nearest - clock_s) <= tolerance_s else []


def draw_person_boxes(frame, people, thickness=None):
    """Light-gray 'person' boxes with a dark outline - context only, not used by the prediction."""
    import cv2

    thickness = thickness or max(frame.shape[1] // 400, 2)
    font_scale = max(frame.shape[1] / 1600.0, 0.6)
    for person in people:
        x0, y0 = int(person.center_x - person.width / 2), int(person.center_y - person.height / 2)
        x1, y1 = int(person.center_x + person.width / 2), int(person.center_y + person.height / 2)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (30, 30, 30), thickness + 2)
        cv2.rectangle(frame, (x0, y0), (x1, y1), PERSON_BOX_BGR, thickness)
        _draw_label(frame, f"person {person.confidence:.2f}", (x0 + 6, max(y0 - 8, 30)), font_scale,
                    color=(30, 30, 30), background=PERSON_BOX_BGR)


def render_side_overlay(video_path, output_path, result, probabilities, predicted_path_fn, decision_time=0.4):
    """
    Draw the analysis on top of the side-camera video:
      - rim marker, detected ball trail (blue)
      - parabola predicted from the frames seen so far (orange)
      - live P(made) bar and the call made at `decision_time` seconds
    Writes an H.264 MP4 (browser-friendly) to `output_path`.
    """
    import subprocess
    import tempfile

    import cv2

    from src.sync_views import ffmpeg_executable
    from src.video_io import open_video

    calibration = result.calibration
    release_clock = result.trajectory.meta["release_clock_s"]
    track = result.ball_track
    blue, orange = _bgr("#257de0"), _bgr("#f47230")
    call_row = probabilities[probabilities["obs_time"] >= decision_time - 1e-9].head(1)
    call_probability = float(call_row["probability"].iloc[0]) if len(call_row) else np.nan

    capture = open_video(video_path)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    font_scale = max(size[0] / 1600.0, 0.6)

    with tempfile.TemporaryDirectory() as temporary_dir:
        raw_path = str(Path(temporary_dir) / "raw.mp4")
        writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            clock = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            since_release = clock - release_clock

            # Person boxes (display only)
            draw_person_boxes(frame, people_at(result, clock))

            # Ball box of this frame
            current = track[np.isclose(track["time_s"], clock, atol=0.004) & track["x_px"].notna()]
            for ball in current.itertuples():
                cv2.rectangle(frame, (int(ball.x_px - ball.w_px / 2), int(ball.y_px - ball.h_px / 2)),
                              (int(ball.x_px + ball.w_px / 2), int(ball.y_px + ball.h_px / 2)), blue, 2)

            # Rim marker
            rim_x, rim_y = int(calibration.rim_x_px), int(calibration.rim_y_px)
            half_rim = int(RIM_RADIUS_M / calibration.meters_per_pixel)
            cv2.line(frame, (rim_x - half_rim, rim_y), (rim_x + half_rim, rim_y), orange, 3)

            # Ball trail
            seen = track[(track["time_s"] <= clock) & track["x_px"].notna()].tail(40)
            for x_px, y_px in zip(seen["x_px"], seen["y_px"]):
                cv2.circle(frame, (int(x_px), int(y_px)), max(int(4 * font_scale), 3), blue, -1)

            # Prediction from frames seen so far
            if 0.06 <= since_release <= 1.2:
                obs_time = min(since_release, 0.9)
                path = predicted_path_fn(result.trajectory, obs_time)
                if path is not None:
                    x_path, y_path = calibration.to_pixels(path["along"], path["height"])
                    points = np.stack([x_path, y_path], axis=1).astype(np.int32)
                    for start in range(0, len(points) - 1, 2):   # dashed line
                        cv2.line(frame, tuple(points[start]), tuple(points[start + 1]), orange, 3, cv2.LINE_AA)
                visible = probabilities[probabilities["obs_time"] <= since_release + 1e-9]
                if len(visible):
                    probability = float(visible["probability"].iloc[-1])
                    _draw_label(frame, f"t = {since_release:4.2f} s   P(made) = {probability * 100:3.0f}%",
                                (30, int(60 * font_scale)), font_scale)
                    bar_width = int(400 * font_scale)
                    top = int(85 * font_scale)
                    cv2.rectangle(frame, (30, top), (30 + bar_width, top + 18), (60, 60, 60), -1)
                    cv2.rectangle(frame, (30, top), (30 + int(bar_width * probability), top + 18), blue, -1)

            if since_release >= decision_time and np.isfinite(call_probability):
                verdict = "MADE" if call_probability >= 0.5 else "MISS"
                _draw_label(frame, f"Call at {decision_time:.2f} s: {verdict} ({call_probability * 100:.0f}%)",
                            (30, int(150 * font_scale)), font_scale * 1.1,
                            background=(160, 90, 20) if verdict == "MADE" else (30, 90, 220))
            writer.write(frame)
        capture.release()
        writer.release()
        subprocess.run([ffmpeg_executable(), "-y", "-loglevel", "error", "-i", raw_path, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path)], check=True)
    return output_path


# ---------------------------------------------------------------------------
# Debug figure: YOLO boxes + pixel -> meter conversion (for README / slides)
# ---------------------------------------------------------------------------
def plot_detection_debug(video_path, result, output_path, num_frames=4, inset_crop_px=160):
    """
    Top row   : full video frames during the flight with the YOLO11 boxes
                (blue = ball; gray = person, only if the detector ran with show_people=True)
                and a zoomed ball inset (inset_crop_px square) in the top-right corner
    Bottom row: (a) ball path in pixels, (b) same path in meters (side view),
                (c) height vs time with the free-parabola fit (gravity check)
    """
    import cv2

    from src.calibration import measure_gravity
    from src.video_io import open_video

    track = result.ball_track.dropna(subset=["x_px"])
    release_clock = result.trajectory.meta["release_clock_s"]
    flight = track[(track["time_s"] >= release_clock) & (track["time_s"] <= release_clock + 1.1)]
    picks = flight.iloc[np.linspace(0, len(flight) - 1, num_frames).astype(int)] if len(flight) else track.head(num_frames)

    figure = plt.figure(figsize=(4.0 * num_frames, 8.2), dpi=120)
    grid = figure.add_gridspec(2, max(num_frames, 3), height_ratios=[1, 1.15])

    # --- Top: frames with boxes ------------------------------------------------
    capture = open_video(video_path)
    for column, row in enumerate(picks.itertuples()):
        capture.set(cv2.CAP_PROP_POS_MSEC, row.time_s * 1000.0)
        ok, frame = capture.read()
        axes = figure.add_subplot(grid[0, column])
        if ok:
            draw_person_boxes(frame, people_at(result, row.time_s), thickness=max(frame.shape[1] // 250, 3))
            x0, y0 = int(row.x_px - row.w_px / 2), int(row.y_px - row.h_px / 2)
            x1, y1 = int(row.x_px + row.w_px / 2), int(row.y_px + row.h_px / 2)
            # Zoomed ball crop, pasted into the top-right corner as an inset.
            top, left = max(int(row.y_px) - inset_crop_px // 2, 0), max(int(row.x_px) - inset_crop_px // 2, 0)
            crop = frame[top:top + inset_crop_px, left:left + inset_crop_px].copy()
            cv2.rectangle(crop, (x0 - left, y0 - top), (x1 - left, y1 - top), _bgr(MADE_COLOR), 2)
            cv2.rectangle(frame, (x0, y0), (x1, y1), _bgr(MADE_COLOR), max(frame.shape[1] // 480, 3))
            inset_size = frame.shape[0] // 3
            if crop.size:
                inset = cv2.resize(crop, (inset_size, inset_size), interpolation=cv2.INTER_NEAREST)
                frame[10:10 + inset_size, -10 - inset_size:-10] = inset
                cv2.rectangle(frame, (frame.shape[1] - 10 - inset_size, 10), (frame.shape[1] - 10, 10 + inset_size),
                              _bgr(MADE_COLOR), 3)
            axes.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        axes.set_title(f"t = {row.time_s - release_clock:+.2f} s   conf {row.confidence:.2f}\n"
                       f"box {row.w_px:.0f} x {row.h_px:.0f} px at ({row.x_px:.0f}, {row.y_px:.0f})",
                       fontsize=8, color=TEXT_PRIMARY, loc="left")
        axes.axis("off")
    capture.release()

    calibration = result.calibration
    # --- (a) pixels ------------------------------------------------------------
    axes = figure.add_subplot(grid[1, 0])
    axes.scatter(track["x_px"], track["y_px"], s=8, color=MADE_COLOR, label="YOLO11 ball centers")
    axes.scatter([calibration.rim_x_px], [calibration.rim_y_px], marker="x", s=80, color=MISSED_COLOR, label="rim (clicked)")
    axes.invert_yaxis()
    axes.set_xlabel("x (px)")
    axes.set_ylabel("y (px, down)")
    axes.set_title("(a) Image coordinates", loc="left", fontsize=10)
    axes.legend(frameon=False, fontsize=8)
    _style_axes(axes)

    # --- (b) meters --------------------------------------------------------------
    axes = figure.add_subplot(grid[1, 1])
    plot_side_view(axes, result.trajectory, None, None)
    axes.set_xlabel("distance to rim center (m)")
    axes.set_ylabel("height (m)")
    axes.set_title(f"(b) Meters  (scale {calibration.meters_per_pixel * 1000:.2f} mm/px)", loc="left", fontsize=10)

    # --- (c) height vs time + gravity fit -----------------------------------------
    axes = figure.add_subplot(grid[1, 2])
    after = result.trajectory.after_release()
    finite = np.isfinite(after.height)
    times, heights = after.t[finite], after.height[finite]
    contact_free = after.along[finite] >= 0.35
    axes.scatter(times, heights, s=10, color=MADE_COLOR, label="measured")
    if contact_free.sum() >= 5:
        measured_g, _ = measure_gravity(times[contact_free], heights[contact_free])
        coefficients = np.polyfit(times[contact_free], heights[contact_free], 2)
        fine_times = np.linspace(0, times[contact_free].max(), 50)
        axes.plot(fine_times, np.polyval(coefficients, fine_times), color=MISSED_COLOR, linewidth=2,
                  label=f"free parabola fit: g = {measured_g:.2f} m/s²")
    axes.axhline(RIM_HEIGHT_M, color=BASELINE_GRAY, linestyle="--", linewidth=1)
    axes.set_xlabel("time after release (s)")
    axes.set_ylabel("height (m)")
    axes.set_title("(c) Height over time", loc="left", fontsize=10)
    axes.legend(frameon=False, fontsize=8)
    _style_axes(axes)

    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)
    return output_path
