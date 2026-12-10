"""
YOLO11 ball detector: video frames -> ball pixel position per frame.

Model: by default our fine-tuned YOLO11m (weights/ball_yolo11m_ft.pt, made by
scripts/finetune_yolo.py from the COCO-pretrained weights). On held-out
videos it finds 97% of balls in flight against 46% for the COCO model
(results/yolo/e6b_recall_by_context_*.csv). If that file is missing, the
COCO-pretrained yolo11m.pt is used, with only class 32 "sports ball". Person boxes are off by default; show_people=True also
returns class 0 "person" boxes (used only by the evaluation in
scripts/eval_yolo_flight.py to tell a ball in flight from a ball in the hands,
never by the prediction).

Fine-tuned weights (scripts/finetune_yolo.py) are also accepted: such a model
has a single "basketball" class and no person class, so person boxes then come
from a small separate COCO model (PERSON_MODEL).
    input  : frame resized/letter-boxed to imgsz x imgsz (RGB, 0-1)
    raw out: tensor (1, 4 + 80, N) -> box (cx, cy, w, h) + 80 class scores
             for N anchor points (8400 at 640 px, 33600 at 1280 px)
    post   : confidence threshold + non-maximum suppression -> boxes

A small ball far from the camera covers only ~20-40 px, so by default we use
the medium model at 1280 px input (the nano model often misses it).

Frame times are read from the video timestamps (phones often record with a
variable frame rate), never from frame_index / fps.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from src.video_io import open_video

SPORTS_BALL_CLASS_ID = 32
PERSON_CLASS_ID = 0
PERSON_CONFIDENCE = 0.4         # people are large and easy; a higher bar avoids clutter
PRETRAINED_MODEL = "yolo11m.pt"
FINETUNED_MODEL = Path(__file__).resolve().parents[1] / "weights" / "ball_yolo11m_ft.pt"
DEFAULT_MODEL = str(FINETUNED_MODEL) if FINETUNED_MODEL.exists() else PRETRAINED_MODEL
# The fine-tuned model is confident on real balls, so a higher bar removes false positives
# at no recall cost; the COCO model needs a low bar to find the ball at all.
FINETUNED_CONFIDENCE = 0.5
PRETRAINED_CONFIDENCE = 0.15
PERSON_MODEL = "yolo11n.pt"     # only used next to a fine-tuned ball model


@dataclass
class Detection:
    center_x: float
    center_y: float
    width: float
    height: float
    confidence: float


def _detections(result):
    """Ultralytics result -> list of (Detection, class id)."""
    boxes = result.boxes
    return [(Detection(float(cx), float(cy), float(w), float(h), float(conf)), class_id)
            for (cx, cy, w, h), conf, class_id in zip(boxes.xywh.cpu().numpy(), boxes.conf.cpu().numpy(),
                                                     boxes.cls.cpu().numpy().astype(int))]


class BallDetector:
    """Runs YOLO11 on frames and returns 'sports ball' candidates."""

    def __init__(self, model_name=DEFAULT_MODEL, image_size=1280, confidence=None, device=None, batch_size=8,
                 show_people=False):
        # Weights are downloaded automatically by Ultralytics on first use.
        self.model = YOLO(model_name)
        names = {int(key): str(value).lower() for key, value in self.model.names.items()}
        self.is_coco = names.get(SPORTS_BALL_CLASS_ID) == "sports ball" and names.get(PERSON_CLASS_ID) == "person"
        if self.is_coco:
            self.ball_class_id = SPORTS_BALL_CLASS_ID
        else:                                       # fine-tuned: the (first) class whose name has "ball"
            self.ball_class_id = next((key for key, name in names.items() if "ball" in name), min(names))
        self.person_model = YOLO(PERSON_MODEL) if show_people and not self.is_coco else None
        self.image_size = image_size
        if confidence is None:
            confidence = PRETRAINED_CONFIDENCE if self.is_coco else FINETUNED_CONFIDENCE
        self.confidence = confidence
        self.device = device or (0 if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.show_people = show_people

    def _predict(self, frames):
        """One YOLO pass -> (balls per frame, people per frame)."""
        people_in_same_pass = self.show_people and self.is_coco
        classes = [self.ball_class_id] + ([PERSON_CLASS_ID] if people_in_same_pass else [])
        results = self.model.predict(frames, imgsz=self.image_size, conf=self.confidence,
                                     classes=classes, device=self.device, verbose=False)
        balls_per_frame, people_per_frame = [], []
        for result in results:
            balls, people = [], []
            for detection, class_id in _detections(result):
                if class_id == self.ball_class_id:
                    balls.append(detection)
                elif detection.confidence >= PERSON_CONFIDENCE:
                    people.append(detection)
            balls_per_frame.append(balls)
            people_per_frame.append(people)
        if self.person_model is not None:
            results = self.person_model.predict(frames, imgsz=self.image_size, conf=PERSON_CONFIDENCE,
                                                classes=[PERSON_CLASS_ID], device=self.device, verbose=False)
            people_per_frame = [[detection for detection, _ in _detections(result)] for result in results]
        return balls_per_frame, people_per_frame

    def detect_frames(self, frames):
        """Detect balls in a list of BGR frames -> list (per frame) of list[Detection]."""
        return self._predict(frames)[0]

    def detect_video(self, video_path, region=None, start_time=0.0, end_time=None, progress=None, frame_step=1):
        """
        Run detection on every frame of a video.

        region: optional (x0, y0, x1, y1) pixel box to search in (speeds up and
                helps small balls); coordinates in the output stay full-frame.
        frame_step: run YOLO on every n-th frame only (a coarse scan of a long video,
                e.g. src/shot_splitter.py); the skipped frames are not decoded.
        Returns (ball candidates per frame, frame times in seconds, frame size (w, h),
                 person boxes per frame - empty lists unless show_people=True).
        """
        capture = open_video(video_path)
        if not capture.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")
        frame_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        offset_x, offset_y = (region[0], region[1]) if region else (0, 0)

        all_candidates, all_people, frame_times, batch, batch_times = [], [], [], [], []

        def flush():
            balls_per_frame, people_per_frame = self._predict(batch)
            for balls, people, time_s in zip(balls_per_frame, people_per_frame, batch_times):
                for detection in balls + people:
                    detection.center_x += offset_x
                    detection.center_y += offset_y
                all_candidates.append(balls)
                all_people.append(people)
                frame_times.append(time_s)
            batch.clear()
            batch_times.clear()

        frame_index = 0
        while True:
            if frame_index % frame_step:
                frame_index += 1
                if not capture.grab():
                    break
                continue
            ok, frame = capture.read()
            if not ok:
                break
            time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            frame_index += 1
            if time_s < start_time:
                continue
            if end_time is not None and time_s > end_time:
                break
            if region:
                x0, y0, x1, y1 = region
                frame = frame[y0:y1, x0:x1]
            batch.append(frame)
            batch_times.append(time_s)
            if len(batch) == self.batch_size:
                flush()
                if progress:
                    progress(frame_index / max(total_frames, 1))
        if batch:
            flush()
        capture.release()
        return all_candidates, np.array(frame_times), frame_size, all_people


def link_ball_track(candidates_per_frame, frame_times, max_jump_diameters=4.0):
    """
    Pick one ball per frame so the picks form a smooth path.

    Strategy: predict the next position with constant velocity from the last
    two accepted detections and take the closest candidate within
    `max_jump_diameters` ball diameters; when nothing is tracked yet, take the
    most confident candidate. Returns a DataFrame with NaN rows for missed frames.
    """
    rows = []
    history = []          # (time, x, y) of accepted detections
    for candidates, time_s in zip(candidates_per_frame, frame_times):
        chosen = None
        if candidates:
            if len(history) >= 2 and time_s - history[-1][0] < 0.25:
                (t1, x1, y1), (t2, x2, y2) = history[-2], history[-1]
                velocity = np.array([x2 - x1, y2 - y1]) / max(t2 - t1, 1e-6)
                predicted = np.array([x2, y2]) + velocity * (time_s - t2)
                distances = [np.hypot(c.center_x - predicted[0], c.center_y - predicted[1]) for c in candidates]
                best = int(np.argmin(distances))
                ball_size = max(candidates[best].width, candidates[best].height)
                if distances[best] <= max_jump_diameters * ball_size:
                    chosen = candidates[best]
            else:
                chosen = max(candidates, key=lambda candidate: candidate.confidence)
        if chosen is not None:
            history.append((time_s, chosen.center_x, chosen.center_y))
            rows.append((time_s, chosen.center_x, chosen.center_y, chosen.width, chosen.height, chosen.confidence))
        else:
            rows.append((time_s, np.nan, np.nan, np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["time_s", "x_px", "y_px", "w_px", "h_px", "confidence"])
