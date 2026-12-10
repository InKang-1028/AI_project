"""
E6b: how well does the pretrained YOLO11 find the ball *in flight*?

E6 counts every labelled ball, including balls held in the hands or dribbled,
which the pipeline never uses. Here each labelled ball is put in a context
using the person boxes that YOLO finds in the same image:

    in_flight    : the ball box does not touch any person box
    near_person  : the ball box overlaps a person box (held, dribbled, or just released)
    no_person    : no person detected, context unknown

One YOLO pass at a very low confidence threshold keeps every candidate, so
recall and false positives can be read off for any threshold afterwards.
The person boxes come from a separate COCO model (yolo11n.pt) and are used only
here, to sort the labelled balls into contexts; the pipeline never detects people.

Usage:
    python scripts/eval_yolo_flight.py --dataset data/roboflow --model yolo11m.pt
    # pretrained vs fine-tuned on the held-out videos only (scripts/finetune_yolo.py):
    python scripts/eval_yolo_flight.py --dataset data/roboflow_by_video --splits test --tag pretrained
    python scripts/eval_yolo_flight.py --dataset data/roboflow_by_video --splits test \
        --model weights/ball_yolo11m_ft.pt --tag finetuned
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ultralytics import YOLO  # noqa: E402

from src.video.ball_detector import BallDetector  # noqa: E402
from eval_yolo_roboflow import MATCH_IOU, box_iou, find_images, read_label_boxes  # noqa: E402

THRESHOLDS = [0.80, 0.65, 0.50, 0.40, 0.30, 0.25, 0.15, 0.10, 0.05, 0.02, 0.01]
SIZE_BINS_PX = [0, 30, 50, 80, 10_000]
CONTEXTS = ["in_flight", "near_person", "no_person"]
PERSON_MODEL = "yolo11n.pt"     # COCO: class 0 = person
PERSON_CONFIDENCE = 0.4         # people are large and easy; a higher bar avoids clutter


def to_corners(detection):
    return (detection.center_x - detection.width / 2, detection.center_y - detection.height / 2,
            detection.center_x + detection.width / 2, detection.center_y + detection.height / 2)


def overlaps(box_a, box_b):
    return box_a[0] < box_b[2] and box_b[0] < box_a[2] and box_a[1] < box_b[3] and box_b[1] < box_a[3]


def ball_context(ball_box, person_boxes):
    if not person_boxes:
        return "no_person"
    return "near_person" if any(overlaps(ball_box, person) for person in person_boxes) else "in_flight"


def collect(model_name, image_paths, image_size, min_confidence):
    """-> (one row per labelled ball, one row per predicted ball)."""
    detector = BallDetector(model_name, image_size=image_size, confidence=min_confidence, batch_size=1)
    person_model = YOLO(PERSON_MODEL)
    label_rows, prediction_rows = [], []
    for image_index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
        label_path = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
        truths = read_label_boxes(label_path, width, height)
        balls = detector.detect_frames([image])[0]
        predictions = [to_corners(ball) for ball in balls]
        confidences = [ball.confidence for ball in balls]
        people = person_model.predict(image, imgsz=image_size, conf=PERSON_CONFIDENCE, classes=[0],
                                      device=detector.device, verbose=False)[0]
        person_boxes = [tuple(box) for box in people.boxes.xyxy.cpu().numpy().tolist()]

        matched_prediction = set()
        for truth in truths:
            hits = [index for index, prediction in enumerate(predictions) if box_iou(truth, prediction) >= MATCH_IOU]
            matched_prediction.update(hits)
            label_rows.append({
                "image": image_path.name,
                "split": image_path.parent.parent.name,
                "context": ball_context(truth, person_boxes),
                "ball_width_px": truth[2] - truth[0],
                "best_confidence": max((confidences[index] for index in hits), default=0.0),
            })
        for index, confidence in enumerate(confidences):
            prediction_rows.append({"image": image_path.name, "confidence": confidence,
                                    "is_false_positive": index not in matched_prediction})
        if (image_index + 1) % 200 == 0:
            print(f"  {image_index + 1}/{len(image_paths)} images")
    return pd.DataFrame(label_rows), pd.DataFrame(prediction_rows)


def summarize(labels, predictions, image_count):
    rows = []
    for threshold in THRESHOLDS:
        row = {"threshold": threshold}
        for context in ["all"] + CONTEXTS:
            subset = labels if context == "all" else labels[labels["context"] == context]
            row[f"recall_{context}"] = float((subset["best_confidence"] >= threshold).mean()) if len(subset) else np.nan
        kept = predictions[predictions["confidence"] >= threshold]
        row["false_positives_per_image"] = kept["is_false_positive"].sum() / image_count
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_by_size(labels, threshold):
    labels = labels.assign(size_bin=pd.cut(labels["ball_width_px"], SIZE_BINS_PX, right=False))
    table = labels.groupby(["context", "size_bin"], observed=True).agg(
        balls=("best_confidence", "size"),
        recall=("best_confidence", lambda values: float((values >= threshold).mean())))
    return table.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "roboflow")
    parser.add_argument("--model", default="yolo11m.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--splits", nargs="+", default=None, help="only these split folders, e.g. test")
    parser.add_argument("--tag", default="", help="suffix for the output file names")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "experiments" / "yolo")
    args = parser.parse_args()

    image_paths = find_images(args.dataset)
    if args.splits:
        image_paths = [path for path in image_paths if path.parent.parent.name in args.splits]
    image_paths = image_paths[: args.max_images]
    if not image_paths:
        sys.exit(f"No images found under {args.dataset}.")
    print(f"{len(image_paths)} images, model {args.model}")

    labels, predictions = collect(args.model, image_paths, args.imgsz, min(THRESHOLDS))
    summary = summarize(labels, predictions, len(image_paths))
    by_size = summarize_by_size(labels, threshold=0.15)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    labels.to_csv(args.output_dir / f"e6b_labelled_balls{suffix}.csv", index=False)
    summary.to_csv(args.output_dir / f"e6b_recall_by_context{suffix}.csv", index=False)
    by_size.to_csv(args.output_dir / f"e6b_recall_by_size{suffix}.csv", index=False)

    print("\nBalls per context:", labels["context"].value_counts().to_dict())
    print("\nRecall by context and threshold:")
    print(summary.round(3).to_string(index=False))
    print("\nRecall by ball width at threshold 0.15:")
    print(by_size.round(3).to_string(index=False))
    print(f"\nSaved -> {args.output_dir}")


if __name__ == "__main__":
    main()
