"""
Swish or Miss - command-line demo.

Predict, while the ball is still in the air, whether a free throw filmed from
the side will go in. Optionally add a second camera behind the shooter for
the left/right offset (3-D).

Examples:
    # side camera only (2-D model)
    python predict_video.py --side side.mp4 --rim-side 1500,502

    # side + behind camera (3-D model), dribble once before the shot (time sync)
    python predict_video.py --side side.mp4 --behind behind.mp4 \
        --rim-side 1500,502 --rim-behind 960,420

Outputs (in --output-dir):
    <name>_overlay.mp4        video with the live P(made) and predicted path
    <name>_trajectory.csv     common-format trajectory (t, along, lateral, height)
    <name>_probabilities.csv  P(made) after each observation time
    <name>_detection_debug.png YOLO boxes on a few frames + pixel -> meter conversion
"""

import argparse
import json
from pathlib import Path

from src.ball_detector import DEFAULT_MODEL, BallDetector
from src.ft_classifier import FreeThrowClassifier, video_model_path
from src.video_pipeline import add_behind_view, predicted_path, probabilities_over_time, side_video_to_trajectory
from src.visualize import plot_detection_debug, render_side_overlay


def parse_point(text):
    """'812,240' -> (812.0, 240.0)"""
    x_text, y_text = text.split(",")
    return float(x_text), float(y_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--side", required=True, type=Path, help="side-camera video (perpendicular to the shot)")
    parser.add_argument("--rim-side", required=True, type=parse_point, help="rim center pixel in the side video: x,y")
    parser.add_argument("--behind", type=Path, help="optional behind-the-shooter video")
    parser.add_argument("--rim-behind", type=parse_point, help="rim center pixel in the behind video: x,y")
    parser.add_argument("--sync-offset", type=float, help="behind_time = side_time + offset (default: dribble bounce, audio as fallback)")
    parser.add_argument("--scale", type=float, help="meters per pixel in the side video (default: gravity ruler)")
    parser.add_argument("--yolo", default=DEFAULT_MODEL, help="YOLO11 weights: our fine-tuned weights/ball_yolo11m_ft.pt if present, else COCO yolo11m.pt")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO input size")
    parser.add_argument("--decision-time", type=float, default=0.4, help="seconds after release for the final call")
    parser.add_argument("--classifier", type=Path, default=video_model_path(),
                        help="default: the video-trained model (E8) if present")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = args.side.stem
    detector = BallDetector(args.yolo, image_size=args.imgsz)
    classifier = FreeThrowClassifier.load(args.classifier)

    # 1. Side camera: YOLO11 -> pixels -> meters -> trajectory
    print(f"[1/4] Detecting the ball in {args.side} with {args.yolo} ...")
    result = side_video_to_trajectory(args.side, args.rim_side, detector, meters_per_pixel=args.scale)

    # 2. Optional behind camera -> lateral offset
    if args.behind:
        if args.rim_behind is None:
            parser.error("--rim-behind is required with --behind")
        print(f"[2/4] Adding the behind view {args.behind} ...")
        add_behind_view(result, args.side, args.behind, args.rim_behind, detector, args.sync_offset)
    else:
        print("[2/4] No behind camera -> 2-D model (side view only)")

    # 3. Prediction over time
    print("[3/4] Predicting ...")
    probabilities = probabilities_over_time(classifier, result.trajectory)
    call = probabilities[probabilities["obs_time"] >= args.decision_time - 1e-9].head(1)

    # 4. Outputs
    print("[4/4] Rendering the overlay video ...")
    overlay_path = args.output_dir / f"{name}_overlay.mp4"
    render_side_overlay(args.side, overlay_path, result, probabilities, predicted_path, args.decision_time)
    plot_detection_debug(args.side, result, args.output_dir / f"{name}_detection_debug.png")
    result.trajectory.to_frame().to_csv(args.output_dir / f"{name}_trajectory.csv", index=False)
    probabilities.to_csv(args.output_dir / f"{name}_probabilities.csv", index=False)

    summary = {
        "model": probabilities["variant"].iloc[0] if len(probabilities) else None,
        "decision_time_s": args.decision_time,
        "p_made_at_decision": float(call["probability"].iloc[0]) if len(call) else None,
        "prediction": ("MADE" if float(call["probability"].iloc[0]) >= 0.5 else "MISS") if len(call) else None,
        "observed_outcome_from_video": result.actual_outcome,
        "ball_detection_rate_in_flight": round(result.detection_rate, 3),
        "meters_per_pixel": round(result.calibration.meters_per_pixel, 6),
        "gravity_check": {key: (round(value, 4) if isinstance(value, float) else value)
                          for key, value in result.gravity.items()},
        "time_sync": {key: value for key, value in result.sync.items() if key not in ("side_bounces", "behind_bounces")} or None,
        "overlay_video": str(overlay_path),
        "detection_debug_figure": str(args.output_dir / f"{name}_detection_debug.png"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
