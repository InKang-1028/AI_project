"""
Read phone videos upright.

Phones that film in portrait store landscape frames plus a rotation flag
(e.g. iPhone: display matrix -90). ffmpeg, players and image viewers apply the
flag, but OpenCV's FFmpeg backend often does not (CAP_PROP_ORIENTATION_AUTO is
off in many builds), so a rim position read from a player would not match the
pixel coordinates YOLO sees. open_video() returns a VideoCapture whose frames,
width and height are always upright, the same picture a player shows.
"""

import cv2

_ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class UprightVideo:
    """cv2.VideoCapture wrapper: read() returns upright frames; get() reports the upright size."""

    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path))
        rotation = int(round(self.capture.get(cv2.CAP_PROP_ORIENTATION_META) or 0)) % 360
        auto_applied = bool(self.capture.get(cv2.CAP_PROP_ORIENTATION_AUTO))
        self.rotate_code = None if auto_applied else _ROTATIONS.get(rotation)
        self.swaps_axes = self.rotate_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE)

    def read(self):
        ok, frame = self.capture.read()
        if ok and self.rotate_code is not None:
            frame = cv2.rotate(frame, self.rotate_code)
        return ok, frame

    def get(self, prop):
        if self.swaps_axes and prop == cv2.CAP_PROP_FRAME_WIDTH:
            prop = cv2.CAP_PROP_FRAME_HEIGHT
        elif self.swaps_axes and prop == cv2.CAP_PROP_FRAME_HEIGHT:
            prop = cv2.CAP_PROP_FRAME_WIDTH
        return self.capture.get(prop)

    def __getattr__(self, name):            # grab, set, isOpened, release, ...
        return getattr(self.capture, name)


def open_video(path):
    return UprightVideo(path)
