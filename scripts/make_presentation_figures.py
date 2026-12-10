"""
Figures for the presentation (docs/presentation/figures/), from the session1 videos
and the results already in result/. Run after run_model.py on session1
(YOLO detections are read from the cache, so this takes about a minute).

    python scripts/make_presentation_figures.py

Writes (16:9-friendly PNG/JPG):
    s1_title_still.jpg          a free throw in flight (behind view)
    s3_two_views.jpg            side + behind camera at the same instant
    s5_physics_fit.png          real shot: flight before the rim -> parabola -> arrival point
    s6_e1..e4                   copies of the NBA experiment figures (experiments/)
    s7_detection.jpg            YOLO ball box + rim, both views (zoomed)
    s7_side_view.jpg, s7_behind_view.jpg   the same, wide strips for the slide panels
    s7_sync.jpg                 three moments, both views, after the time alignment
    s7_camera_drift.png         behind camera: rim position over the session (tripod sag, moved)
    s7_rim_ruler.jpg            rim ellipse fitted in both views (rim = 45.7 cm ruler)
    s7_measurement_steps.png    AUC / accuracy after each measurement fix (arrival model)
    s7_probability_by_outcome.png  P(made) per shot, made vs. missed shots
    s7_report_rim_top_view.png, s7_report_arcs_side_view.png   session report figures (English labels)
    s9_session_flow.png         where each shot came down, in shooting order (English)
"""

import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.common.constants import RIM_HEIGHT_M, SEED  # noqa: E402
from src.common.video_io import open_video  # noqa: E402

SESSION = REPO / "result" / "clips"                # run_model.py clips (session1)
REPORT = REPO / "result"                      # run_model.py output (session1)
OUT = REPO / "docs" / "presentation" / "figures"
STEPS = REPO / "docs" / "presentation" / "data" / "measurement_steps.csv"

BLUE, ORANGE = "#257de0", "#f47230"        # made / missed (same as src/common/style.py)
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                     "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 160, "savefig.bbox": "tight"})


def frame_at(video, time_s):
    capture = open_video(video)
    capture.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"cannot read {video} at {time_s:.2f} s")
    return frame


def label(image, text, scale=1.4):
    out = image.copy()
    thickness = max(int(scale * 2), 2)
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(out, (0, 0), (width + 30, height + 30), (255, 255, 255), -1)
    cv2.putText(out, text, (15, height + 15), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), thickness, cv2.LINE_AA)
    return out


def splits():
    return pd.read_csv(SESSION / "splits.csv").set_index("clip")


def shot_clock(clip):
    """Time of the shot (ball first above the rim row) inside the clip, seconds."""
    row = splits().loc[clip]
    return row["shot_time_s"] - row["side_start_s"]


# ---------------------------------------------------------------------------
def title_still(clip="shot23"):
    t = shot_clock(clip) + 0.25
    image = frame_at(SESSION / f"{clip}_behind.mp4", t)
    cv2.imwrite(str(OUT / "s1_title_still.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])


def two_views(clip="shot23"):
    t = shot_clock(clip) + 0.15
    side, behind = frame_at(SESSION / f"{clip}_side.mp4", t), frame_at(SESSION / f"{clip}_behind.mp4", t)
    side, behind = label(side, "Side camera (60 fps)", 2.4), label(behind, "Behind camera (30 fps)", 2.4)
    cv2.imwrite(str(OUT / "s3_two_views.jpg"), np.hstack([side, behind]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def sync_strip(clip="shot04"):
    t0 = shot_clock(clip)
    rows = []
    for view, x0, y0 in (("side", 380, 450), ("behind", 160, 400)):
        tiles = []
        for dt in (-0.4, 0.0, 0.4):
            tile = frame_at(SESSION / f"{clip}_{view}.mp4", t0 + dt)[y0:y0 + 700, x0:x0 + 700]
            tiles.append(label(cv2.resize(tile, (420, 420)), f"{view}  {dt:+.1f} s", scale=0.8))
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(OUT / "s7_sync.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def detection_zoom(clip="shot23"):
    """Ball box from the cached YOLO run + the per-clip rim, zoomed around the ball."""
    from src.video.ball_detector import BallDetector, link_ball_track
    from src.video.shot_splitter import rim_band

    detector = BallDetector()
    row = splits().loc[clip]
    t = shot_clock(clip) + 0.2
    tiles = []
    for view in ("side", "behind"):
        video = SESSION / f"{clip}_{view}.mp4"
        rim = (row[f"rim_{view}_x"], row[f"rim_{view}_y"])
        region = rim_band(video, 897) if view == "side" else None      # same settings as the analysis -> cache hit
        candidates, times, _ = detector.detect_video(video, region=region)
        track = link_ball_track(candidates, times)
        ball = track.iloc[int(np.argmin(np.abs(track["time_s"] - t)))]
        image = frame_at(video, float(ball["time_s"]))
        if np.isfinite(ball["x_px"]):
            x0, y0 = int(ball["x_px"] - ball["w_px"] / 2), int(ball["y_px"] - ball["h_px"] / 2)
            cv2.rectangle(image, (x0, y0), (int(x0 + ball["w_px"]), int(y0 + ball["h_px"])), (224, 125, 37), 3)
        cv2.drawMarker(image, (int(rim[0]), int(rim[1])), (48, 114, 244), cv2.MARKER_CROSS, 30, 3)
        cx = int(np.clip((ball["x_px"] + rim[0]) / 2 if np.isfinite(ball["x_px"]) else rim[0], 300, 780))
        cy = int(np.clip((ball["y_px"] + rim[1]) / 2 if np.isfinite(ball["y_px"]) else rim[1], 300, 1620))
        crop = image[cy - 300:cy + 300, cx - 300:cx + 300]
        tiles.append(label(cv2.resize(crop, (600, 600)), f"{view}: ball box, rim +", scale=0.9))
        # Wide strip for a 16:9 slide panel: full width, rows around the ball and the rim.
        middle = int(np.nanmean([ball["y_px"], rim[1]])) if np.isfinite(ball["y_px"]) else int(rim[1])
        top = int(np.clip(middle - 235, 0, image.shape[0] - 470))
        cv2.imwrite(str(OUT / f"s7_{view}_view.jpg"), image[top:top + 470], [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(OUT / "s7_detection.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])


def rim_ruler():
    import json

    from src.video.rim_tracker import fit_rim_ellipse, median_frame

    sync = json.loads((SESSION / "sync.json").read_text())
    tiles = []
    for view, video, rim, ball_width in (("side", sync["side_video"], sync["rim_side"], 25.8),
                                         ("behind", sync["behind_video"], sync["rim_behind"], 40.3)):
        video = REPO / video
        capture = open_video(video)
        duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        image = median_frame(video, np.linspace(0.25 * duration, 0.75 * duration, 30))
        cx, cy, a, b, _ = fit_rim_ellipse(image, rim, ball_width)
        crop = image[int(cy) - 60:int(cy) + 60, int(cx) - 80:int(cx) + 80].copy()
        big = cv2.resize(crop, (640, 480), interpolation=cv2.INTER_CUBIC)
        cv2.ellipse(big, (320, 240), (a * 4, b * 4), 0, 0, 360, (23, 160, 0), 3)
        cv2.drawMarker(big, (320, 240), (48, 114, 244), cv2.MARKER_CROSS, 24, 3)
        tiles.append(label(big, f"{view}: rim 45.7 cm = {2 * a} px", scale=0.9))
    cv2.imwrite(str(OUT / "s7_rim_ruler.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])


def camera_drift():
    """Behind camera: rim found by template matching every 2 s over the whole recording."""
    import json

    from src.video.rim_tracker import RimTracker

    sync = json.loads((SESSION / "sync.json").read_text())
    video = REPO / sync["behind_video"]
    capture = open_video(video)
    duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    tracker = RimTracker(video, sync["rim_behind"])
    times = np.arange(2.0, duration - 1, 2.0)
    matches = [tracker.at(t) for t in times]
    tracker.release()
    good = np.array([m.score >= 0.85 for m in matches])
    x = np.array([m.x for m in matches]) - sync["rim_behind"][0]
    y = np.array([m.y for m in matches]) - sync["rim_behind"][1]
    shots = splits()["shot_time_s"] + sync["offset_s"]

    figure, axes = plt.subplots(figsize=(9, 3.6))
    axes.axhline(0, color=GRID, lw=1)
    axes.plot(times[good], y[good], ".", color=BLUE, ms=6, label="rim up/down (y)")
    axes.plot(times[good], x[good], ".", color=ORANGE, ms=6, label="rim left/right (x)")
    axes.set_ylim(-60, 200)
    kept = times[good]
    gaps = np.diff(kept)
    if len(gaps) and gaps.max() > 6:                       # the longest stretch without the rim: camera moved
        start, end = kept[np.argmax(gaps)], kept[np.argmax(gaps) + 1]
        axes.axvspan(start, end, color="#d9d9d9", alpha=0.6, lw=0)
        axes.text((start + end) / 2, 190, "camera\nmoved", ha="center", va="top", color=INK_2, fontsize=10)
    for t in shots[(shots > 0) & (shots < duration)]:
        axes.axvline(t, color=INK_2, lw=0.5, alpha=0.35)
    axes.set_xlabel("Behind-camera time (s)   (thin lines: shots)")
    axes.set_ylabel("Rim position vs. the click (px)")
    axes.set_title("Behind camera: rim position in the picture over the session", loc="left", color=INK)
    axes.legend(frameon=False, loc="lower right")
    figure.savefig(OUT / "s7_camera_drift.png")
    plt.close(figure)


def physics_fit(clip="shot23"):
    """Real shot: parabola through the flight before the rim (contact-free) -> arrival point at rim height."""
    from src.common.trajectory import Trajectory
    from src.model.ballistics import evaluate_ballistic, rim_crossing_time
    from src.report.measure import CONTACT_FREE_ALONG_M, measure_shot

    frame = pd.read_csv(REPORT / "trajectories" / f"{clip}.csv")
    flight = frame[(frame["t"] >= 0) & frame["height"].notna() & frame["along"].notna()]
    seen = flight[flight["along"] >= CONTACT_FREE_ALONG_M]
    after = flight[(flight["along"] < CONTACT_FREE_ALONG_M) & (flight["t"] > seen["t"].max())]
    params, values = measure_shot(Trajectory.from_frame(frame, made=1, shot_id=clip))
    t = np.linspace(0, rim_crossing_time(params) + 0.05, 200)
    along, _, height = evaluate_ballistic(params, t)
    keep = (along > -0.3) & ((height > RIM_HEIGHT_M - 0.05) | (t < 0.3))

    figure, axes = plt.subplots(figsize=(9, 4.2))
    axes.plot(along[keep], height[keep], "--", color=ORANGE, lw=2, label="fitted parabola (gravity known)")
    axes.plot(after["along"], after["height"], "o", color="#b3b3b3", ms=5, label="near the rim (not used)")
    axes.plot(seen["along"], seen["height"], "o", color=BLUE, ms=6, label="flight before the rim (used)")
    axes.plot([-0.23, 0.23], [RIM_HEIGHT_M, RIM_HEIGHT_M], color=INK, lw=4, solid_capstyle="round")
    axes.text(0, RIM_HEIGHT_M - 0.2, "rim", ha="center", color=INK, fontsize=11)
    axes.plot([values["depth"]], [RIM_HEIGHT_M], "*", color=ORANGE, ms=16, markeredgecolor="white", zorder=5)
    axes.annotate(f"arrival point\n{100 * values['depth']:+.0f} cm front/back, {100 * values['lateral']:+.0f} cm left/right",
                  (values["depth"], RIM_HEIGHT_M), (values["depth"] + 2.9, RIM_HEIGHT_M - 0.75), color=INK,
                  fontsize=10.5, arrowprops={"arrowstyle": "-", "color": INK_2})
    axes.invert_xaxis()                                       # shooter on the left, rim on the right
    axes.set_xlabel("Distance to the rim center (m)")
    axes.set_ylabel("Height (m)")
    axes.set_title(f"Real shot ({clip}): flight before the rim -> where it arrives at rim height", loc="left", color=INK)
    axes.legend(frameon=False, loc="lower left")
    axes.set_aspect("equal", adjustable="datalim")
    figure.savefig(OUT / "s5_physics_fit.png")
    plt.close(figure)


STEP_FILES = [("1. crop around the rim", "shots_1_band_crop.csv"), ("2. + rim tracking", "shots_2_rim_tracking.csv"),
              ("3. + rim center (ellipse)", "shots_3_rim_center.csv"), ("4. + rim as ruler (left/right)", "shots_4_rim_ruler.csv")]


def measurement_steps():
    """
    Our session measured after each fix (saved measurements, docs/presentation/data), all scored by the
    same arrival model. Shots that hit the backboard (today's result/shots.csv) are left out of the scores.
    """
    from sklearn.metrics import roc_auc_score

    from src.model.arrival import FEATURES, ArrivalClassifier, arrival_features
    classifier = ArrivalClassifier.load()
    today = pd.read_csv(REPORT / "shots.csv")
    # The saved steps use the old clip numbers (same for all four files): find today's backboard shots there
    # (same release, so the same launch angle and apex as in step 4).
    step4 = pd.read_csv(STEPS.parent / STEP_FILES[-1][1])
    old_backboard = {step4.loc[(np.hypot(step4["launch_angle_deg"] - shot["launch_angle_deg"],
                                         step4["apex_height"] - shot["apex_height"])).idxmin(), "shot_id"]
                     for _, shot in today[today["backboard"]].iterrows()}
    sources = [(name, frame[~frame["shot_id"].isin(old_backboard)])
               for name, frame in ((name, pd.read_csv(STEPS.parent / file)) for name, file in STEP_FILES)]
    rng = np.random.default_rng(SEED)
    rows = []
    for name, shots in sources:
        shots = shots[shots["made"] >= 0]
        backboard = np.zeros(len(shots), dtype=bool)
        depth = shots["depth"].to_numpy()
        table = pd.DataFrame([arrival_features(d, l, e) for d, l, e in zip(depth, shots["lateral"], shots["entry_angle_deg"])],
                             columns=FEATURES).assign(backboard=backboard)
        made, probability = shots["made"].to_numpy(), classifier.probabilities(table)
        boot = []
        for _ in range(2000):
            index = rng.integers(0, len(made), len(made))
            if 0 < made[index].sum() < len(index):
                boot.append(roc_auc_score(made[index], probability[index]))
        rows.append({"step": name, "shots": len(made), "made": int(made.sum()), "auc": roc_auc_score(made, probability),
                     "auc_ci_low": np.percentile(boot, 2.5), "auc_ci_high": np.percentile(boot, 97.5),
                     "accuracy_at_0_5": float(np.mean((probability >= 0.5) == made)), "all_missed": 1 - made.mean()})
    table = pd.DataFrame(rows)
    table.round(3).to_csv(STEPS, index=False)

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    names = table["step"].tolist()
    y = np.arange(len(names))[::-1]
    for axes, column, base, base_label, title in ((left, "auc", 0.5, "chance 0.5", "AUC"),
                                                  (right, "accuracy_at_0_5", table["all_missed"].iloc[-1],
                                                   "always 'missed'", "Accuracy (threshold 0.5)")):
        axes.barh(y, table[column], color=BLUE, height=0.55)
        axes.axvline(base, color=INK_2, lw=1.2, ls=":")
        axes.text(base + 0.01, y.min() - 0.6, base_label, color=INK_2, fontsize=10, ha="left", va="center")
        for yy, value in zip(y, table[column]):
            axes.text(value + 0.01, yy, f"{value:.2f}", va="center", color=INK, fontsize=11)
        axes.set_xlim(0, 1.08)
        axes.set_ylim(y.min() - 0.9, y.max() + 0.5)
        axes.set_title(title, loc="left", color=INK)
        axes.set_yticks(y)
        axes.set_yticklabels(names if axes is left else [])
        axes.grid(axis="x", color=GRID)
    figure.suptitle(f"Our session: same arrival model, measurement fixed step by step ({int(table['shots'].iloc[-1])} shots, backboard hits left out)",
                    x=0.01, y=1.04, ha="left", color=INK)
    figure.savefig(OUT / "s7_measurement_steps.png")
    plt.close(figure)


def session_flow():
    """Where each shot came down (depth, left/right at rim height) in shooting order - English, for the slides."""
    import json
    shots = pd.read_csv(REPORT / "shots.csv")
    targets = json.loads((REPO / "models" / "shooting_reference.json").read_text())["made_percentiles"]
    figure, axes = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True)
    order = np.arange(1, len(shots) + 1)
    for axis, (quantity, label) in zip(axes, [("depth", "front/back (cm)\n+ short / - long"),
                                              ("lateral", "left/right (cm)\n+ left / - right")]):
        axis.axhspan(targets[quantity]["p25"] * 100, targets[quantity]["p75"] * 100, color=GRID, zorder=0)
        axis.axhline(0, color=INK_2, lw=0.8)
        values = shots[quantity] * 100
        axis.plot(order, values, color=INK_2, lw=0.8, alpha=0.5, zorder=1)
        for made, color, marker in ((1, BLUE, "o"), (0, ORANGE, "X")):
            chosen = (shots["made"] == made).to_numpy()
            axis.scatter(order[chosen], values[chosen], color=color, marker=marker, s=36, edgecolor="white",
                         linewidth=1, zorder=3, label="made" if made else "missed")
        axis.set_ylabel(label, fontsize=10)
        axis.grid(False)
    axes[0].legend(loc="upper right", frameon=False, fontsize=9, ncol=2)
    axes[-1].set_xlabel("shot order  (gray band: made NBA free throws, middle 50 %)", fontsize=10)
    axes[0].set_title("Session flow: where each shot came down at rim height", loc="left", fontsize=12)
    figure.tight_layout()
    figure.savefig(OUT / "s9_session_flow.png")
    plt.close(figure)


def probability_by_outcome():
    shots = pd.read_csv(REPORT / "shots.csv")
    figure, axes = plt.subplots(figsize=(8, 3.0))
    rng = np.random.default_rng(SEED)
    for row, (made, color, name) in enumerate(((0, ORANGE, "missed"), (1, BLUE, "made"))):
        values = shots.loc[shots["made"] == made, "p_made"]
        axes.plot(values, row + rng.uniform(-0.12, 0.12, len(values)), "o", color=color, ms=8, alpha=0.9,
                  markeredgecolor="white", markeredgewidth=1.5)
        axes.text(1.01, row, f"{name} (n={len(values)})", va="center", color=INK)
    axes.set_yticks([])
    axes.spines["left"].set_visible(False)
    axes.set_xlim(0, 1)
    axes.set_xlabel("Predicted P(made) from the arrival point")
    axes.set_title("Our session: prediction per shot, by real outcome", loc="left", color=INK)
    axes.grid(axis="x", color=GRID)
    figure.savefig(OUT / "s7_probability_by_outcome.png")
    plt.close(figure)


def copies():
    pairs = {"e1_arrival_error.png": "s6_e1_arrival_error.png", "e2_performance.png": "s6_e2_performance.png",
             "e3_2d_vs_3d.png": "s6_e3_2d_vs_3d.png", "e4_probability_map.png": "s6_e4_probability_map.png"}
    for source, target in pairs.items():
        if (REPO / "experiments" / source).exists():
            shutil.copy(REPO / "experiments" / source, OUT / target)


def report_figures_english():
    """s7_report_*.png: the report figures of result/ with English labels (the program's own are Korean)."""
    import tempfile

    from src.common.trajectory import Trajectory
    from src.model.arrival import ArrivalClassifier
    from src.report import figures, to_shot
    from src.report.diagnose import make_report
    from src.report.reference import load_reference

    english = {"band": "made NBA free throws (middle 50 %)", "made": "made", "missed": "missed", "unknown": "unknown",
               "lateral_axis": "left/right at rim height (cm): + left / - right", "not_measured": " - not measured",
               "depth_axis": "front/back at rim height (cm)\n+ short / - long", "top_title": "Where the ball came down (shooter's view)",
               "apex_band": "apex of made NBA free throws (middle 50 %)", "distance": "distance to rim center (m)",
               "height": "height (m)", "arcs_title": "My shot arcs (fitted parabola)",
               "flow_depth": "front/back (cm)\n+ short / - long", "flow_lateral": "left/right (cm)\n+ left / - right",
               "flow_x": "shot order (gray band: made NBA free throws, middle 50 %)", "flow_title": "Session flow"}
    assert set(english) == set(figures.FIGURE_TEXT)
    made = pd.read_csv(REPORT / "shots.csv").set_index("shot_id")["made"]
    classifier = ArrivalClassifier.load()
    shots = []
    for path in sorted((REPORT / "trajectories").glob("*.csv")):
        if path.stem in made.index:
            trajectory = Trajectory.from_frame(pd.read_csv(path), made=int(made[path.stem]), shot_id=path.stem)
            shots.append(to_shot(trajectory, classifier))
    reference = load_reference()
    report = make_report(shots, classifier, reference)
    korean, figures.FIGURE_TEXT = figures.FIGURE_TEXT, english
    figures.use_korean_font = lambda plt: None           # English labels: the default font is fine
    try:
        with tempfile.TemporaryDirectory() as folder:
            figures.plot_report_figures(report, shots, reference, Path(folder))
            for name in ("rim_top_view.png", "arcs_side_view.png"):
                shutil.copy(Path(folder) / name, OUT / f"s7_report_{name}")
    finally:
        figures.FIGURE_TEXT = korean


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for step in (copies, title_still, two_views, sync_strip, physics_fit, measurement_steps,
                 probability_by_outcome, session_flow, report_figures_english, rim_ruler, camera_drift, detection_zoom):
        print(step.__name__)
        try:
            step()
        except Exception as error:             # one broken figure should not stop the others
            print(f"  failed: {error}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
