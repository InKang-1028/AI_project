"""
Swish or Miss - Gradio web app.

Tabs
    1. NBA replay       : pick an NBA free throw, watch P(made) change as the ball flies
    2. Analyze my shot  : upload a side-camera clip, click the rim, get the overlay video
    3. Experiment results: figures E1-E5 from results/

Run:
    python app.py            # then open http://127.0.0.1:7860
"""

import tempfile
from pathlib import Path

import cv2
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ball_detector import BallDetector  # noqa: E402
from src.video_io import open_video  # noqa: E402
from src.constants import RIM_HEIGHT_M, RIM_RADIUS_M  # noqa: E402
from src.features import OBSERVATION_TIMES_S, extract_features  # noqa: E402
from src.ft_classifier import FreeThrowClassifier, video_model_path  # noqa: E402
from src.trajectory import tables_to_trajectories  # noqa: E402
from src.video_pipeline import predicted_path, probabilities_over_time, side_video_to_trajectory  # noqa: E402
from src.visualize import MADE_COLOR, MISSED_COLOR, plot_side_view, render_side_overlay  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data" / "processed"

classifier = FreeThrowClassifier.load()                          # NBA replay: clean tracking data
video_classifier = FreeThrowClassifier.load(video_model_path())  # our videos (E8)
_detector = None


def get_detector():
    """Load YOLO11 lazily (first video analysis only)."""
    global _detector
    if _detector is None:
        _detector = BallDetector()
    return _detector


# ---------------------------------------------------------------------------
# Tab 1: NBA replay
# ---------------------------------------------------------------------------
def load_nba_shots(limit=300):
    shots_path, frames_path = DATA_DIR / "ft_shots.parquet", DATA_DIR / "ft_frames.parquet"
    if not shots_path.exists():
        return {}, []
    shots_table = pd.read_parquet(shots_path).tail(limit)        # later games = mostly unseen in demos
    frames_table = pd.read_parquet(frames_path)
    frames_table = frames_table[frames_table["shot_id"].isin(shots_table["shot_id"])]
    trajectories = {t.shot_id: t for t in tables_to_trajectories(shots_table, frames_table)}
    choices = [f"{t.shot_id} | {t.meta.get('shooter', '?')} | {'made' if t.made else 'missed'}"
               for t in trajectories.values()]
    return trajectories, choices


NBA_TRAJECTORIES, NBA_CHOICES = load_nba_shots()


def nba_replay(choice, obs_time):
    """Side view + probability curve for one NBA free throw observed up to obs_time."""
    if not choice:
        return None, "Pick a free throw."
    trajectory = NBA_TRAJECTORIES[choice.split(" | ")[0]]
    times = np.array([t for t in np.arange(0.04, 0.92, 0.04)])
    probabilities = [classifier.predict_trajectory(trajectory, float(t))[0] for t in times]
    probability_now = classifier.predict_trajectory(trajectory, obs_time)[0]

    figure, (side_axes, curve_axes) = plt.subplots(1, 2, figsize=(11, 4), dpi=110,
                                                    gridspec_kw={"width_ratios": [1.4, 1]})
    plot_side_view(side_axes, trajectory, obs_time, "Side view (blue = frames seen so far)")
    path = predicted_path(trajectory, obs_time)
    if path is not None:
        side_axes.plot(path["along"], path["height"], color=MISSED_COLOR, linestyle="--", linewidth=2)
    curve_axes.plot(times, probabilities, color=MADE_COLOR, linewidth=2)
    curve_axes.axvline(obs_time, color="#666666", linewidth=1)
    curve_axes.axhline(0.5, color="#8c8c8c", linestyle="--", linewidth=1)
    curve_axes.set_ylim(0, 1)
    curve_axes.set_xlabel("Time after release (s)")
    curve_axes.set_title("P(made) as the ball flies", loc="left", fontsize=10)
    curve_axes.grid(True, color="#e6e6e6")
    figure.tight_layout()

    features = extract_features(trajectory, obs_time)
    actual = "MADE" if trajectory.made else "MISSED"
    call = "MADE" if probability_now >= 0.5 else "MISS"
    text = (f"**After {obs_time:.2f} s:** P(made) = **{probability_now * 100:.0f}%** -> call: **{call}**  \n"
            f"Actual result: **{actual}**  \n"
            f"Release speed {features['release_speed']:.2f} m/s, launch angle {features['launch_angle_deg']:.1f} deg, "
            f"predicted entry angle {features['entry_angle_deg']:.1f} deg")
    return figure, text


# ---------------------------------------------------------------------------
# Tab 2: analyze my shot
# ---------------------------------------------------------------------------
def first_frame(video_path, at_fraction=0.5):
    """A frame from the middle of the clip so the user can click the rim."""
    if not video_path:
        return None
    capture = open_video(video_path)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(total * at_fraction))
    ok, frame = capture.read()
    capture.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def on_rim_click(image, event: gr.SelectData):
    """Store the clicked rim pixel and mark it on the preview."""
    x_px, y_px = event.index
    marked = image.copy()
    cv2.circle(marked, (int(x_px), int(y_px)), 12, (244, 114, 48), 3)
    return marked, f"{x_px},{y_px}"


def analyze_video(video_path, rim_text, decision_time, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Upload a side-camera video first.")
    if not rim_text:
        raise gr.Error("Click the rim center on the preview image first.")
    rim_px = tuple(float(value) for value in rim_text.split(","))

    progress(0.05, desc="YOLO11 ball detection")
    result = side_video_to_trajectory(video_path, rim_px, get_detector(),
                                      progress=lambda fraction: progress(0.05 + 0.6 * fraction, desc="YOLO11"))
    progress(0.7, desc="Predicting")
    probabilities = probabilities_over_time(video_classifier, result.trajectory)
    progress(0.8, desc="Rendering")
    output_path = Path(tempfile.mkdtemp()) / "overlay.mp4"
    render_side_overlay(video_path, output_path, result, probabilities, predicted_path, decision_time)

    call = probabilities[probabilities["obs_time"] >= decision_time - 1e-9].head(1)
    probability = float(call["probability"].iloc[0]) if len(call) else float("nan")
    gravity = result.gravity
    summary = (
        f"### Call at {decision_time:.2f} s: **{'MADE' if probability >= 0.5 else 'MISS'}** "
        f"(P(made) = {probability * 100:.0f}%)\n"
        f"- What the video shows at the rim: **{result.actual_outcome}**\n"
        f"- Ball found in {result.detection_rate * 100:.0f}% of flight frames\n"
        f"- Scale: {result.calibration.meters_per_pixel * 1000:.2f} mm/px (gravity ruler); "
        f"ball-size scale differs by {abs(gravity['scale_agreement'] - 1) * 100:.1f}%\n"
        f"- Gravity check with the ball-size scale: {gravity['measured_g']:.2f} m/s^2 "
        f"({'pass' if gravity['passed'] else 'outside 9.8 +- 0.5'})"
    )
    return str(output_path), probabilities.rename(columns={"obs_time": "time after release (s)"}), summary


# ---------------------------------------------------------------------------
# Tab 3: results
# ---------------------------------------------------------------------------
RESULT_FIGURES = [
    ("E1  Crossing-point error", "e1_position_error.png"),
    ("E2  How soon do we know?", "e2_performance_curve.png"),
    ("E3  One camera (2-D) vs 3-D", "e3_2d_vs_3d.png"),
    ("E4  Feature importance", "e4_feature_importance.png"),
    ("E5  Most confident mistakes", "e5_failure_cases.png"),
]


# ---------------------------------------------------------------------------
def build_app():
    with gr.Blocks(title="Swish or Miss") as app:
        gr.Markdown("# Swish or Miss\nPredict a free throw **while the ball is still in the air**.")

        with gr.Tab("NBA replay"):
            if not NBA_CHOICES:
                gr.Markdown("NBA data not found. Run `python scripts/download_sportvu.py --num-games 2` and "
                            "`python scripts/build_ft_dataset.py` first.")
            else:
                shot_choice = gr.Dropdown(NBA_CHOICES, value=NBA_CHOICES[0], label="Free throw")
                obs_slider = gr.Slider(0.04, 0.9, value=0.4, step=0.04, label="Seconds after release")
                replay_plot = gr.Plot()
                replay_text = gr.Markdown()
                for control in (shot_choice, obs_slider):
                    control.change(nba_replay, [shot_choice, obs_slider], [replay_plot, replay_text])
                app.load(nba_replay, [shot_choice, obs_slider], [replay_plot, replay_text])

        with gr.Tab("Analyze my shot"):
            gr.Markdown("1. Upload a **side-camera** clip (camera at a right angle to the shot).  "
                        "2. Click the **rim center** on the preview.  3. Press *Analyze*.")
            with gr.Row():
                video_input = gr.Video(label="Side-camera video", sources=["upload"])
                preview = gr.Image(label="Click the rim center", interactive=False, type="numpy")
            rim_box = gr.Textbox(label="Rim pixel (x,y)")
            decision_slider = gr.Slider(0.2, 0.8, value=0.4, step=0.04, label="Make the call at (s after release)")
            analyze_button = gr.Button("Analyze", variant="primary")
            overlay_video = gr.Video(label="Result")
            summary_text = gr.Markdown()
            probability_table = gr.Dataframe(label="P(made) over time")

            video_input.change(first_frame, video_input, preview)
            preview.select(on_rim_click, preview, [preview, rim_box])
            analyze_button.click(analyze_video, [video_input, rim_box, decision_slider],
                                 [overlay_video, probability_table, summary_text])

        with gr.Tab("Experiment results"):
            for title, file_name in RESULT_FIGURES:
                path = RESULTS_DIR / file_name
                if path.exists():
                    gr.Image(str(path), label=title, interactive=False)
            headline = RESULTS_DIR / "headline.csv"
            if headline.exists():
                gr.Dataframe(pd.read_csv(headline), label="Headline numbers")
    return app


if __name__ == "__main__":
    build_app().launch()
