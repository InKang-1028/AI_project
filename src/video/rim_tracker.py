"""
Follow the rim's pixel position through a long recording.

A phone on a tripod is rarely perfectly still: it sags slowly, or is moved and
set up again. The rim position the user reads from one frame then drifts away
from the truth, and every left/right and depth value is measured relative to it
(session1: the behind camera was moved mid-session; the rim shifted by 43 px,
about one ball width, which turned made shots into "25 cm right" ones).

The rim is found again in other frames by template matching: a patch around
the given rim position in a reference frame (by default the middle of the
video - the frame app.py shows for the rim click) is searched for in the
frame at the requested time (normalized cross-correlation, grayscale).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from src.common.video_io import open_video

PATCH_HALF_WIDTH = 60           # template: rim +- this many pixels (rim, net and part of the board)
PATCH_HALF_HEIGHT = 40
MIN_SCORE = 0.7                 # below this the match is not trusted (camera being moved, rim hidden)


@dataclass
class RimMatch:
    x: float
    y: float
    score: float

    @property
    def trusted(self):
        return self.score >= MIN_SCORE


def _gray_frame(capture, time_s):
    capture.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = capture.read()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)


class RimTracker:
    def __init__(self, video_path, rim_px, reference_time_s=None):
        self.capture = open_video(video_path)
        if reference_time_s is None:
            frames, fps = self.capture.get(cv2.CAP_PROP_FRAME_COUNT), self.capture.get(cv2.CAP_PROP_FPS)
            reference_time_s = 0.5 * frames / fps if fps else 0.0
        reference = _gray_frame(self.capture, reference_time_s)
        if reference is None:
            raise ValueError(f"cannot read the reference frame of {video_path}")
        height, width = reference.shape
        x, y = int(round(rim_px[0])), int(round(rim_px[1]))
        self.x0, self.y0 = max(x - PATCH_HALF_WIDTH, 0), max(y - PATCH_HALF_HEIGHT, 0)
        x1, y1 = min(x + PATCH_HALF_WIDTH, width), min(y + PATCH_HALF_HEIGHT, height)
        self.template = reference[self.y0:y1, self.x0:x1]
        self.rim_px = (float(rim_px[0]), float(rim_px[1]))

    def at(self, time_s):
        """RimMatch at that time (rim position in that frame and the match score)."""
        frame = _gray_frame(self.capture, time_s)
        if frame is None:
            return RimMatch(*self.rim_px, score=0.0)
        scores = cv2.matchTemplate(frame, self.template, cv2.TM_CCOEFF_NORMED)
        _, best, _, (left, top) = cv2.minMaxLoc(scores)
        return RimMatch(self.rim_px[0] + left - self.x0, self.rim_px[1] + top - self.y0, float(best))

    def release(self):
        self.capture.release()


def rim_positions(video_path, rim_px, times_s, reference_time_s=None):
    """
    List of RimMatch, one per entry of times_s. An entry may be a list of times
    (e.g. several moments of one clip): the best match among them is kept, because
    at some moments the ball or the shooter's head hides the rim.
    """
    tracker = RimTracker(video_path, rim_px, reference_time_s)
    try:
        return [max((tracker.at(time_s) for time_s in np.atleast_1d(times)), key=lambda match: match.score)
                for times in times_s]
    finally:
        tracker.release()


# ---------------------------------------------------------------------------
# Rim center from the rim ring (sub-click precision)
# ---------------------------------------------------------------------------
# A click is a few pixels off, and in a side view about 1 px = 1 cm of depth.
# The rim is a circle of known size, seen as a flat ellipse: an ellipse is fitted
# to the image edges around the click, on the median of many frames (the
# ball, the shooter and the net's motion disappear). The ellipse's half width
# is tied to the ball size seen in the same video (rim diameter 45.7 cm, ball
# 24 cm), otherwise a small arc of the ring - the part not hidden by the board
# - fits as well as the whole ring.
RIM_SEARCH_PX = 20
RIM_HALF_WIDTH_PER_BALL_WIDTH = (0.6, 1.2)   # range around 0.457 / 0.24 / 2 = 0.95 (YOLO boxes are a bit loose)
MAX_REFINE_SHIFT_PX = 15


def median_frame(video_path, times_s):
    capture = open_video(video_path)
    frames = []
    for time_s in times_s:
        capture.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
        ok, frame = capture.read()
        if ok:
            frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError(f"cannot read frames of {video_path}")
    return np.median(np.array(frames), axis=0).astype(np.uint8)


def fit_rim_ellipse(image, rim_px, ball_width_px, search_px=RIM_SEARCH_PX):
    """(center_x, center_y, half_width, half_height, score) of the best rim ellipse near rim_px."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edges = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    edges = cv2.GaussianBlur(edges, (3, 3), 0)
    height, width = gray.shape
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    xs = np.arange(int(rim_px[0]) - search_px, int(rim_px[0]) + search_px + 1)
    ys = np.arange(int(rim_px[1]) - search_px, int(rim_px[1]) + search_px + 1)
    low, high = (ratio * ball_width_px for ratio in RIM_HALF_WIDTH_PER_BALL_WIDTH)
    best = (-1.0, None)
    for half_width in range(max(int(low), 3), int(high) + 1):
        for half_height in range(2, int(0.6 * half_width) + 1):
            px = np.clip(xs[:, None, None] + np.round(half_width * np.cos(angles)).astype(int), 0, width - 1)
            py = np.clip(ys[None, :, None] + np.round(half_height * np.sin(angles)).astype(int), 0, height - 1)
            # 40th percentile of the edge strength along the ellipse: the whole ring must be on edges,
            # but a part may be hidden (board, net).
            scores = np.percentile(edges[py, px], 40, axis=2)
            i, j = np.unravel_index(np.argmax(scores), scores.shape)
            if scores[i, j] > best[0]:
                best = (float(scores[i, j]), (float(xs[i]), float(ys[j]), half_width, half_height))
    score, (center_x, center_y, half_width, half_height) = best
    return center_x, center_y, half_width, half_height, score


def refine_rim_center(video_path, rim_px, ball_width_px, num_frames=30, log=print, view=""):
    """
    The clicked rim position moved to the center of the fitted rim ellipse, on the
    median of frames from the middle half of the video (the same part the tracker's
    reference frame comes from). Returns rim_px unchanged when the fit moves it
    implausibly far.
    Returns (center_x, center_y, rim_width_px); rim_width_px is None when the click is kept.
    The rim width is a ruler of known size (45.7 cm) at the rim's distance.
    """
    capture = open_video(video_path)
    frames, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    duration = frames / fps if fps else 0.0
    image = median_frame(video_path, np.linspace(0.25 * duration, 0.75 * duration, num_frames))
    center_x, center_y, half_width, half_height, _ = fit_rim_ellipse(image, rim_px, ball_width_px)
    shift = np.hypot(center_x - rim_px[0], center_y - rim_px[1])
    if shift > MAX_REFINE_SHIFT_PX:
        log(f"  {view} rim: fitted ellipse {shift:.0f} px from the click - keeping the click")
        return float(rim_px[0]), float(rim_px[1]), None
    log(f"  {view} rim: {rim_px[0]:.0f},{rim_px[1]:.0f} -> {center_x:.0f},{center_y:.0f} "
        f"(ellipse {2 * half_width}x{2 * half_height} px)")
    return center_x, center_y, float(2 * half_width)
