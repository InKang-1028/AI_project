"""
YOLO11 ball detector: video frames -> ball pixel position per frame.

Model: by default our fine-tuned YOLO11m (weights/ball_yolo11m_ft.pt, made by
scripts/finetune_yolo.py from the COCO-pretrained weights). On held-out
videos it finds 97% of balls in flight against 46% for the COCO model
(experiments/yolo/e6b_recall_by_context_*.csv). If that file is missing, the
COCO-pretrained yolo11m.pt is used, with only class 32 "sports ball".
    input  : frame resized/letter-boxed to imgsz x imgsz (RGB, 0-1)
    raw out: tensor (1, 4 + 80, N) -> box (cx, cy, w, h) + 80 class scores
             for N anchor points (8400 at 640 px, 33600 at 1280 px)
    post   : confidence threshold + non-maximum suppression -> boxes

A small ball far from the camera covers only ~20-40 px, so by default we use
the medium model at 1280 px input (the nano model often misses it).

Frame times are read from the video timestamps (phones often record with a
variable frame rate), never from frame_index / fps.
"""

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from src.common.video_io import open_video

SPORTS_BALL_CLASS_ID = 32
PRETRAINED_MODEL = "yolo11m.pt"
REPO_ROOT = Path(__file__).resolve().parents[2]
FINETUNED_MODEL = REPO_ROOT / "weights" / "ball_yolo11m_ft.pt"
DEFAULT_MODEL = str(FINETUNED_MODEL) if FINETUNED_MODEL.exists() else PRETRAINED_MODEL
# The fine-tuned model is confident on real balls, so a higher bar removes false positives
# at no recall cost; the COCO model needs a low bar to find the ball at all.
FINETUNED_CONFIDENCE = 0.5
PRETRAINED_CONFIDENCE = 0.15
# YOLO on a whole video is the slow step; everything after it (rim, scale, sync, left/right)
# is re-run often while it is being improved. Detections are cached per video + settings.
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "detections"
CACHE_VERSION = 1               # bump when the detection output changes
# Cache keys once also held a "person boxes" flag (always off for the pipeline); kept in the key
# so detections saved before stay valid.
_KEY_PEOPLE_FLAG = False



class _CacheUnpickler(pickle.Unpickler):
    """Cache files written before src/ was split into packages name the old module."""

    def find_class(self, module, name):
        return super().find_class("src.video.ball_detector" if module == "src.ball_detector" else module, name)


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
                 cache_dir=DEFAULT_CACHE_DIR):
        # Weights are downloaded automatically by Ultralytics on first use.
        self.model = YOLO(model_name)
        names = {int(key): str(value).lower() for key, value in self.model.names.items()}
        self.is_coco = names.get(SPORTS_BALL_CLASS_ID) == "sports ball"
        if self.is_coco:
            self.ball_class_id = SPORTS_BALL_CLASS_ID
        else:                                       # fine-tuned: the (first) class whose name has "ball"
            self.ball_class_id = next((key for key, name in names.items() if "ball" in name), min(names))
        self.image_size = image_size
        if confidence is None:
            confidence = PRETRAINED_CONFIDENCE if self.is_coco else FINETUNED_CONFIDENCE
        self.confidence = confidence
        self.device = device or (0 if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.model_name = str(model_name)
        self.cache_dir = Path(cache_dir) if cache_dir else None     # None: no cache

    def detect_frames(self, frames):
        """Detect balls in a list of BGR frames -> list (per frame) of list[Detection]."""
        results = self.model.predict(frames, imgsz=self.image_size, conf=self.confidence,
                                     classes=[self.ball_class_id], device=self.device, verbose=False)
        return [[detection for detection, _ in _detections(result)] for result in results]

    def _cache_path(self, video_path, settings):
        """Cache file for this video + detection settings (video changed -> other key)."""
        video = Path(video_path).resolve()
        stat = video.stat()
        model = Path(self.model_name)
        model_id = (str(model.resolve()), model.stat().st_size, model.stat().st_mtime_ns) if model.exists() \
            else self.model_name
        key = repr((str(video), stat.st_size, stat.st_mtime_ns, model_id, self.image_size, self.confidence,
                    _KEY_PEOPLE_FLAG, CACHE_VERSION) + settings)
        return self.cache_dir / f"{video.stem}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.pkl"

    def detect_video(self, video_path, region=None, start_time=0.0, end_time=None, progress=None, frame_step=1):
        """
        Run detection on every frame of a video (cached: the same video with the same
        settings is read back from cache_dir instead of running YOLO again).

        region: optional (x0, y0, x1, y1) pixel box to search in (speeds up and
                helps small balls); coordinates in the output stay full-frame.
        frame_step: run YOLO on every n-th frame only (a coarse scan of a long video,
                e.g. src/shot_splitter.py); the skipped frames are not decoded.
        Returns (ball candidates per frame, frame times in seconds, frame size (w, h)).
        """
        settings = (tuple(region) if region else None, float(start_time),
                    None if end_time is None else float(end_time), int(frame_step))
        cache_path = self._cache_path(video_path, settings) if self.cache_dir else None
        if cache_path is not None and cache_path.exists():
            with open(cache_path, "rb") as file:
                return _CacheUnpickler(file).load()[:3]   # older cache files have a 4th item (unused)
        result = self._detect_video(video_path, region, start_time, end_time, progress, frame_step)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(".tmp")
            with open(temporary, "wb") as file:
                pickle.dump(result, file)
            temporary.replace(cache_path)
        return result

    def _detect_video(self, video_path, region, start_time, end_time, progress, frame_step):
        capture = open_video(video_path)
        if not capture.isOpened():
            raise FileNotFoundError(f"cannot open video: {video_path}")
        frame_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        offset_x, offset_y = (region[0], region[1]) if region else (0, 0)

        all_candidates, frame_times, batch, batch_times = [], [], [], []

        def flush():
            for balls, time_s in zip(self.detect_frames(batch), batch_times):
                for detection in balls:
                    detection.center_x += offset_x
                    detection.center_y += offset_y
                all_candidates.append(balls)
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
        return all_candidates, np.array(frame_times), frame_size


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
