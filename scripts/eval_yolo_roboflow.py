"""
E6: does the *pretrained* YOLO11 (no fine-tuning) find the ball in amateur
free-throw footage? Compared against the labels of the Roboflow dataset
"basketball-ball-segments-from-shooting-videos".

Download the dataset yourself (a free Roboflow account is required; check its
license on the dataset page) in "YOLOv8" format and unzip it, e.g. to
data/roboflow/. Both box labels and polygon (segmentation) labels are read;
polygons are converted to their bounding box.

Metrics per model size
    detection rate   : share of labelled balls matched by a prediction (IoU >= 0.3)
    false positives  : predictions not matching any label, per image
    center error     : median distance between matched centers (px)
    mean IoU         : of matched pairs
    ms / image       : inference time

Usage:
    python scripts/eval_yolo_roboflow.py --dataset data/roboflow --models yolo11n.pt yolo11s.pt yolo11m.pt
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.video.ball_detector import BallDetector  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
MATCH_IOU = 0.3


def read_label_boxes(label_path, image_width, image_height):
    """YOLO txt label -> list of (x0, y0, x1, y1) in pixels (boxes or polygons)."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        values = [float(value) for value in line.split()[1:]]
        if len(values) == 4:                       # cx cy w h (normalized)
            center_x, center_y, width, height = values
            x0, x1 = center_x - width / 2, center_x + width / 2
            y0, y1 = center_y - height / 2, center_y + height / 2
        elif len(values) >= 6:                     # polygon x1 y1 x2 y2 ...
            xs, ys = values[0::2], values[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        else:
            continue
        boxes.append((x0 * image_width, y0 * image_height, x1 * image_width, y1 * image_height))
    return boxes


def box_iou(box_a, box_b):
    x0, y0 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x1, y1 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def find_images(dataset_dir):
    """All images with a sibling 'labels' folder (YOLO export layout: */images/*, */labels/*)."""
    images = [path for path in dataset_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(path for path in images if "images" in path.parts)


def evaluate_model(model_name, image_paths, image_size, confidence):
    detector = BallDetector(model_name, image_size=image_size, confidence=confidence, batch_size=1)
    detector.detect_frames([cv2.imread(str(image_paths[0]))])   # warm-up: keep model loading out of the timing
    matched, labelled, false_positives, center_errors, ious, seconds = 0, 0, 0, [], [], 0.0
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
        # YOLO export layout: <split>/images/x.jpg  <->  <split>/labels/x.txt
        label_path = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
        truths = read_label_boxes(label_path, width, height)

        start = time.perf_counter()
        detections = detector.detect_frames([image])[0]
        seconds += time.perf_counter() - start
        predictions = [(d.center_x - d.width / 2, d.center_y - d.height / 2,
                        d.center_x + d.width / 2, d.center_y + d.height / 2) for d in detections]

        # Greedy one-to-one matching by IoU.
        used = set()
        for truth in truths:
            labelled += 1
            scores = [(box_iou(truth, prediction), index) for index, prediction in enumerate(predictions) if index not in used]
            if scores:
                best_iou, best_index = max(scores)
                if best_iou >= MATCH_IOU:
                    used.add(best_index)
                    matched += 1
                    ious.append(best_iou)
                    prediction = predictions[best_index]
                    center_errors.append(np.hypot((truth[0] + truth[2] - prediction[0] - prediction[2]) / 2,
                                                  (truth[1] + truth[3] - prediction[1] - prediction[3]) / 2))
        false_positives += len(predictions) - len(used)

    return {
        "model": model_name,
        "images": len(image_paths),
        "labelled_balls": labelled,
        "detection_rate": matched / max(labelled, 1),
        "false_positives_per_image": false_positives / max(len(image_paths), 1),
        "median_center_error_px": float(np.median(center_errors)) if center_errors else np.nan,
        "mean_iou": float(np.mean(ious)) if ious else np.nan,
        "ms_per_image": 1000 * seconds / max(len(image_paths), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "roboflow")
    parser.add_argument("--models", nargs="+", default=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"])
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--max-images", type=int, default=500)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "experiments" / "e6_yolo_roboflow.csv")
    args = parser.parse_args()

    image_paths = find_images(args.dataset)[: args.max_images]
    if not image_paths:
        sys.exit(f"No images found under {args.dataset}. Download the Roboflow dataset in YOLOv8 format first.")
    print(f"{len(image_paths)} images")

    rows = []
    for model_name in args.models:
        row = evaluate_model(model_name, image_paths, args.imgsz, args.conf)
        rows.append(row)
        print({key: (round(value, 3) if isinstance(value, float) else value) for key, value in row.items()})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
