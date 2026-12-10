"""
Physical and court constants shared by every module.

All internal computations use SI units (meters, seconds).
SportVU data comes in feet, so it is converted once at load time.
"""

FEET_TO_METERS = 0.3048

# --- Reproducibility (one seed for the project, src/seeding.py) ----------
SEED = 0
TRAIN_NOISE_SEED = SEED + 1    # video-like noise on the training copies
TEST_NOISE_SEED = SEED + 2     # different noise on the test copies

# --- Gravity -------------------------------------------------------------
GRAVITY_MPS2 = 9.81

# --- Hoop geometry (official NBA / FIBA dimensions) ----------------------
RIM_HEIGHT_M = 3.05            # 10 ft
RIM_DIAMETER_M = 0.457         # 18 in
RIM_RADIUS_M = RIM_DIAMETER_M / 2.0
BALL_DIAMETER_M = 0.24         # size-7 ball, ~9.4 in
BALL_RADIUS_M = BALL_DIAMETER_M / 2.0

# --- SportVU court frame (feet, as stored in the raw logs) ---------------
SPORTVU_FPS = 25.0
COURT_LENGTH_FT = 94.0
COURT_WIDTH_FT = 50.0
# Rim centers: 5.25 ft from each baseline, centered across the width.
LEFT_RIM_XY_FT = (5.25, 25.0)
RIGHT_RIM_XY_FT = (88.75, 25.0)
# Free-throw line is 13.75 ft (4.19 m) from the rim center.
FREE_THROW_DISTANCE_M = 13.75 * FEET_TO_METERS

# --- Release definition --------------------------------------------------
# t = 0 of every shot is the first frame where the ball rises above this
# height on its way up. Typical NBA free-throw release heights are 2.3-2.7 m,
# so 2.6 m is "just after the ball left the hand" for almost every shooter.
RELEASE_HEIGHT_M = 2.6
