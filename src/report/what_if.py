"""
3. What if (model): each shot is re-simulated with one thing fixed (physics: a new parabola),
and the arrival classifier (src/model/arrival.py) scores where and how the fixed shot reaches
the rim -> the gain in P(made) ranks what to fix first.
"""

import numpy as np

from src.model.ballistics import rim_crossing_time
from src.report.measure import _derived, arrival


def score(classifier, params, has_lateral):
    """P(made) of a parabola from its arrival at rim height."""
    values = arrival(params)
    lateral = values["lateral"] if has_lateral else np.nan
    return classifier.probability(values["depth"], lateral, values["entry_angle_deg"], values["backboard"])

def _with_launch(params, speed, angle_deg):
    """Same release point and sideways speed, new speed / angle in the vertical plane."""
    angle = np.radians(angle_deg)
    new = {key: np.array(value, dtype=float) for key, value in params.items()}
    new["along"][1] = -speed * np.cos(angle)
    new["height"][1] = speed * np.sin(angle)
    return new

def _planar_speed(params):
    return float(np.hypot(params["along"][1], params["height"][1]))

def _planar_angle(params):
    return float(np.degrees(np.arctan2(params["height"][1], -params["along"][1])))

def _speed_for_depth(params, angle_deg, target_depth):
    """Release speed (same angle) that brings the ball down at `target_depth` (bisection)."""
    def depth_error(speed):
        depth = _derived(_with_launch(params, speed, angle_deg))["depth"]
        return depth - target_depth if np.isfinite(depth) else np.inf   # no rim crossing = far too short
    low, high = 0.5 * _planar_speed(params), 1.6 * _planar_speed(params)
    if not (depth_error(low) > 0 > depth_error(high)):
        return None
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if depth_error(middle) > 0 else (low, middle)
    return (low + high) / 2

def fix_depth(params, target_depth):
    speed = _speed_for_depth(params, _planar_angle(params), target_depth)
    return None if speed is None else _with_launch(params, speed, _planar_angle(params))

def fix_arc(params, target_entry_angle):
    """Change the launch angle so the entry angle hits the target, keeping the same depth."""
    original_depth = _derived(params)["depth"]
    if not np.isfinite(original_depth):
        return None

    def entry_angle_for(angle):
        speed = _speed_for_depth(params, angle, original_depth)
        if speed is None:
            return np.nan, None
        candidate = _with_launch(params, speed, angle)
        return _derived(candidate)["entry_angle_deg"], candidate

    low, high = 25.0, 75.0
    angle_low, _ = entry_angle_for(low)
    angle_high, _ = entry_angle_for(high)
    if not (np.isfinite(angle_low) and np.isfinite(angle_high) and angle_low <= target_entry_angle <= angle_high):
        return None
    for _ in range(40):                             # entry angle grows with launch angle
        middle = (low + high) / 2
        angle_middle, _ = entry_angle_for(middle)
        if not np.isfinite(angle_middle):
            return None
        low, high = (middle, high) if angle_middle < target_entry_angle else (low, middle)
    return entry_angle_for((low + high) / 2)[1]

def fix_lateral(params, target_lateral=0.0):
    entry_time = rim_crossing_time(params)
    if not np.isfinite(entry_time) or not np.all(np.isfinite(params["lateral"])):
        return None
    new = {key: np.array(value, dtype=float) for key, value in params.items()}
    new["lateral"][1] = (target_lateral - new["lateral"][0]) / entry_time
    return new

def what_if(shots, classifier, reference):
    """
    Mean P(made) of the re-simulated shots as they were and with each fix.
    Returns {fix name: (mean P before, mean P after, shots it applied to)}.
    """
    targets = reference["made_percentiles"]
    fixes = {
        "depth": lambda p: fix_depth(p, targets["depth"]["p50"]),
        "arc": lambda p: fix_arc(p, targets["entry_angle_deg"]["p50"]),
        "lateral": lambda p: fix_lateral(p, targets["lateral"]["p50"]),
    }
    results = {}
    for name, fix in fixes.items():
        before, after = [], []
        for shot in shots:
            if name == "lateral" and not shot.measurements["has_lateral"]:
                continue
            fixed = fix(shot.params)
            if fixed is None:
                continue
            has_lateral = shot.measurements["has_lateral"]
            before.append(score(classifier, shot.params, has_lateral))
            after.append(score(classifier, fixed, has_lateral))
        if before:
            results[name] = (float(np.mean(before)), float(np.mean(after)), len(before))
    return results
