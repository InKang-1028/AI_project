"""
Pixel -> meter conversion for our own videos, plus the gravity sanity check.

Side camera (perpendicular to the shooting line)
    The rim center is clicked once. The image scale (meters per pixel) is
    measured two independent ways:
      1. gravity as a ruler (default): the curvature of the ball's pixel
         height over time is gravity in px/s^2 -> 9.81 / that = m per px
      2. ball size: a size-7 ball is 0.24 m wide; YOLO measures its width in
         pixels on every frame (boxes tend to be a few % too large)
    Optionally a known distance between two clicked points can be used
    instead (e.g. backboard width 1.80 m).
        along  = (rim_x - x_px) * scale * direction    (direction: shooter side)
        height = RIM_HEIGHT + (rim_y - y_px) * scale

Behind camera (behind the shooter, looking at the rim)
    The ball moves away from the camera, so the scale changes every frame.
    We use the ball's own apparent width per frame:
        lateral = (x_px - rim_x) * BALL_DIAMETER / width_px(frame)
    (assumes the camera sits on the shooter-rim line, so that line projects
    onto the vertical image line through the rim center).

Gravity check
    Fit height(t) = h0 + v0 t - a t^2 / 2 with `a` free, using the ball-size
    scale. A correct calibration and correct timestamps give a ~ 9.8 m/s^2.
    (With the gravity scale this is 9.81 by construction, so the check is
    reported with the independent ball-size scale.)
"""

from dataclasses import dataclass

import numpy as np

from src.common.constants import BALL_DIAMETER_M, GRAVITY_MPS2, RIM_DIAMETER_M, RIM_HEIGHT_M

GRAVITY_TOLERANCE = 0.5     # m/s^2, acceptance band of the gravity check


@dataclass
class SideViewCalibration:
    rim_x_px: float
    rim_y_px: float
    meters_per_pixel: float
    direction: int = 1          # +1 if the shooter is left of the rim in the image, -1 if right

    def to_meters(self, x_px, y_px):
        x_px, y_px = np.asarray(x_px, dtype=float), np.asarray(y_px, dtype=float)
        along = (self.rim_x_px - x_px) * self.meters_per_pixel * self.direction
        height = RIM_HEIGHT_M + (self.rim_y_px - y_px) * self.meters_per_pixel
        return along, height

    def to_pixels(self, along, height):
        """Inverse mapping (used to draw predictions on the video)."""
        x_px = self.rim_x_px - np.asarray(along) / (self.meters_per_pixel * self.direction)
        y_px = self.rim_y_px - (np.asarray(height) - RIM_HEIGHT_M) / self.meters_per_pixel
        return x_px, y_px


def scale_from_ball_size(widths_px, heights_px=None):
    """Meters per pixel from the median detected ball size (robust to a few bad boxes)."""
    sizes = np.asarray(widths_px, dtype=float)
    if heights_px is not None:
        # Motion blur stretches the box along the motion; the smaller side is closer to the true size.
        sizes = np.minimum(sizes, np.asarray(heights_px, dtype=float))
    sizes = sizes[np.isfinite(sizes)]
    if len(sizes) == 0:
        raise ValueError("no ball detections to estimate the scale from")
    return BALL_DIAMETER_M / float(np.median(sizes))


def scale_from_gravity(times, y_px):
    """
    Use gravity as a ruler: during free flight the ball's image height follows
    y_px(t) = y0 + v t + (a_px / 2) t^2, where a_px is gravity in pixels / s^2.
    Since gravity is 9.81 m/s^2, meters per pixel = 9.81 / a_px.
    Needs correct timestamps and a camera perpendicular to the flight.
    """
    times, y_px = np.asarray(times, dtype=float), np.asarray(y_px, dtype=float)
    finite = np.isfinite(times) & np.isfinite(y_px)
    if finite.sum() < 6:
        return np.nan
    curvature = np.polyfit(times[finite], y_px[finite], 2)[0]     # image y grows downward
    acceleration_px = 2.0 * curvature
    return GRAVITY_MPS2 / acceleration_px if acceleration_px > 0 else np.nan


def scale_from_reference(point_a_px, point_b_px, distance_m):
    """Meters per pixel from two clicked points a known distance apart."""
    pixel_distance = float(np.hypot(point_a_px[0] - point_b_px[0], point_a_px[1] - point_b_px[1]))
    return distance_m / pixel_distance


def shooter_direction(x_px, rim_x_px):
    """+1 if the ball starts left of the rim (moves right), -1 otherwise."""
    first_x = x_px[np.isfinite(x_px)][0]
    return 1 if first_x < rim_x_px else -1


def calibrate_side_view(ball_track, rim_px, meters_per_pixel=None):
    """Build a SideViewCalibration from the linked ball track (see ball_detector.link_ball_track)."""
    if meters_per_pixel is None:
        meters_per_pixel = scale_from_ball_size(ball_track["w_px"], ball_track["h_px"])
    direction = shooter_direction(ball_track["x_px"].to_numpy(), rim_px[0])
    return SideViewCalibration(rim_px[0], rim_px[1], meters_per_pixel, direction)


def behind_view_lateral(x_px, width_px, rim_x_px, box_scale=1.0):
    """
    Sideways offset (m) seen by the behind camera, using the ball's own size as
    the per-frame scale. box_scale: detected box size / true ball size (YOLO boxes
    are larger than the ball - blur, loose boxes; see ball_box_scale); the box is
    divided by it so the ball keeps its true 24 cm. Positive = left of the shooter (the camera looks at the
    rim from behind the shooter, so the shooter's left is the image's left),
    the same sign as the NBA tracking data (src/shot_extractor.to_shot_frame).
    """
    x_px, width_px = np.asarray(x_px, dtype=float), np.asarray(width_px, dtype=float)
    return (rim_x_px - x_px) * BALL_DIAMETER_M * box_scale / width_px


def boxes_at_rim_distance(y_px, width_px, rim_y_px, rim_width_px):
    """
    Behind view: ball box sizes while the ball comes down to the rim (after the apex,
    within one rim width of the rim row) - then it is about as far from the camera
    as the rim. (On the way up it is closer to the camera and looks larger.)
    Returns the box sizes divided by the size the ball must have there
    (BALL_DIAMETER_M / RIM_DIAMETER_M of the rim width).
    """
    y_px, width_px = np.asarray(y_px, dtype=float), np.asarray(width_px, dtype=float)
    if rim_width_px is None or not np.isfinite(rim_width_px) or not np.isfinite(y_px).any():
        return np.array([])
    apex = int(np.nanargmin(np.where(np.isfinite(y_px), y_px, np.inf)))
    after_apex = np.arange(len(y_px)) > apex
    near = after_apex & np.isfinite(width_px) & (np.abs(y_px - rim_y_px) <= rim_width_px)
    return width_px[near] / (rim_width_px * BALL_DIAMETER_M / RIM_DIAMETER_M)


def ball_box_scale(ratios, min_boxes=10, limits=(0.8, 1.8)):
    """
    Detected ball box size / true ball size, with the rim as the ruler: the median of
    boxes_at_rim_distance() over many shots (at 30 fps a shot has only ~2 such frames,
    so collect them over a session). YOLO boxes are larger than the ball (motion
    blur, loose boxes): session1 behind camera 1.30.
    Returns 1.0 (no correction) with too few boxes or an implausible value.
    """
    ratios = np.asarray(ratios, dtype=float)
    ratios = ratios[np.isfinite(ratios)]
    if len(ratios) < min_boxes:
        return 1.0
    scale = float(np.median(ratios))
    return scale if limits[0] <= scale <= limits[1] else 1.0


# ---------------------------------------------------------------------------
# Gravity sanity check
# ---------------------------------------------------------------------------
def measure_gravity(times, heights):
    """Fit a free parabola to height(t) and return the implied gravity (m/s^2) and fit RMSE (m)."""
    finite = np.isfinite(times) & np.isfinite(heights)
    if finite.sum() < 5:
        return np.nan, np.nan
    coefficients = np.polyfit(times[finite], heights[finite], 2)
    residuals = heights[finite] - np.polyval(coefficients, times[finite])
    return float(-2.0 * coefficients[0]), float(np.sqrt(np.mean(residuals**2)))


def gravity_check(times, heights):
    """Return dict(measured_g, rmse, passed) for the flight part of a trajectory."""
    measured, rmse = measure_gravity(times, heights)
    return {"measured_g": measured, "fit_rmse_m": rmse,
            "passed": bool(np.isfinite(measured) and abs(measured - GRAVITY_MPS2) <= GRAVITY_TOLERANCE)}
