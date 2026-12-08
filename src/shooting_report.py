"""
Session shooting report: measure every shot, compare with made NBA free
throws, and rank what to fix first.

    1. measure   (physics) : parabola fitted to each shot's contact-free flight
                             -> launch angle, speed, apex, entry angle,
                             depth error (short / long), left / right error
    2. reference (data)    : the "good range" of each quantity is the middle
                             50 % (25th-75th percentile) of made NBA free throws
                             (models/shooting_reference.json, built by
                             scripts/build_shooting_reference.py)
    3. diagnose  (rules)   : the session median outside that range -> a finding;
                             a spread much larger than NBA shooters' -> a finding
    4. rank      (model)   : "what if" - each shot is re-simulated with one
                             thing fixed (physics), the trained classifier
                             scores the fixed shot, and the findings are
                             ordered by the gain in P(made)
    5. text      (template): numbers are filled into fixed sentences

Only rim-relative geometry (entry angle, depth, left/right) is compared with
NBA shots: it is the same physics for anyone. Release speed and height depend
on body size, so they are reported but not judged against NBA values.

Sign conventions (same as src/trajectory.py):
    depth   = along at the moment the ball falls through rim height;
              > 0 the ball comes down before the rim center (short), < 0 long
    lateral = sideways offset at that moment; > 0 left / < 0 right of the
              shooter (src/trajectory.py)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import GRAVITY_MPS2, RELEASE_HEIGHT_M, RIM_HEIGHT_M
from src.features import evaluate_ballistic, fit_ballistic, rim_crossing_time
from src.trajectory import Trajectory

REFERENCE_PATH = Path(__file__).resolve().parents[1] / "models" / "shooting_reference.json"
CONTACT_FREE_ALONG_M = 0.35          # the ball cannot touch the rim farther than this from its center
MIN_FIT_FRAMES = 5
# A fit outside these limits is not a clean free-throw flight (tracking glitch, rebound, ...);
# about 3 % of the NBA shots fail them.
MAX_RELEASE_HEIGHT_ERROR_M = 0.3     # the fitted height at t = 0 must be close to RELEASE_HEIGHT_M
RELEASE_ALONG_RANGE_M = (3.3, 5.0)   # distance to the rim center at release
MAX_FIT_RMSE_M = 0.15
SIMULATION_STEP_S = 0.04             # SportVU frame time, as in training
SIMULATION_OBS_TIME_S = 0.80         # the classifier scores the first 0.8 s of the (re-simulated) flight
MIN_SHOTS_FOR_TRENDS = 8             # below this the report says the trends are uncertain
SPREAD_FACTOR = 1.5                  # spread > 1.5 x the typical NBA shooter's spread -> finding
SCATTER_FACTOR = 1.5                 # share outside the made 10-90 % band > 1.5 x the NBA share -> finding
SCATTER_MIN_SHARE = 0.30
MIN_GAIN_TO_RECOMMEND = 0.02         # P(made) gain below 2 %p is not worth a tip
MODEL_FLAG_GAIN = 0.05               # what-if gain this large -> reported even if no rule fired
GOOD_SESSION_RATE = 0.85             # made share above this -> the report says the tips are fine-tuning


# ---------------------------------------------------------------------------
# 1. Measure
# ---------------------------------------------------------------------------
def contact_free_flight(trajectory):
    """Frames after release and before the ball first comes near the rim."""
    flight = trajectory.after_release()
    near_rim = np.flatnonzero(flight.along < CONTACT_FREE_ALONG_M)
    keep = np.arange(len(flight.t)) < (near_rim[0] if len(near_rim) else len(flight.t))
    keep &= np.isfinite(flight.height) & np.isfinite(flight.along)
    return Trajectory(flight.t[keep], flight.along[keep], flight.lateral[keep], flight.height[keep],
                      flight.made, flight.shot_id, dict(flight.meta))


def _derived(params, gravity=GRAVITY_MPS2):
    """Launch / entry quantities of a fitted parabola."""
    a0, a1 = params["along"]
    b0, b1 = params["lateral"]
    c0, c1 = params["height"]
    horizontal_speed = -a1
    lateral_speed = b1 if np.isfinite(b1) else 0.0
    values = {
        "release_height": c0,
        "release_speed": float(np.sqrt(horizontal_speed ** 2 + c1 ** 2 + lateral_speed ** 2)),
        "launch_angle_deg": float(np.degrees(np.arctan2(c1, horizontal_speed))),
        "apex_height": c0 + c1 ** 2 / (2 * gravity) if c1 > 0 else c0,
        "entry_angle_deg": np.nan, "depth": np.nan, "lateral": np.nan,
    }
    entry_time = rim_crossing_time(params, gravity)
    if np.isfinite(entry_time):
        values["entry_angle_deg"] = float(np.degrees(np.arctan2(gravity * entry_time - c1, abs(horizontal_speed))))
        values["depth"] = a0 + a1 * entry_time
        if np.isfinite(b0) and np.isfinite(b1):
            values["lateral"] = b0 + b1 * entry_time
    return values


def check_flight(params, rmse):
    """Reason why this fit is not a clean free-throw flight, or None if it is."""
    if abs(params["height"][0] - RELEASE_HEIGHT_M) > MAX_RELEASE_HEIGHT_ERROR_M:
        return f"does not start at release height ({params['height'][0]:.2f} m)"
    if not RELEASE_ALONG_RANGE_M[0] <= params["along"][0] <= RELEASE_ALONG_RANGE_M[1]:
        return f"released {params['along'][0]:.2f} m from the rim, not from the free-throw line"
    if rmse > MAX_FIT_RMSE_M:
        return f"not a clean parabola (fit error {rmse * 100:.0f} cm)"
    return None


def measure_shot(trajectory, return_reason=False):
    """
    Fitted parabola parameters + measurements of one shot, or None if it
    cannot be fitted or is not a clean free-throw flight (with
    return_reason=True: (None, reason)).
    """
    def rejected(reason):
        return (None, reason) if return_reason else None

    flight = contact_free_flight(trajectory)
    if len(flight.t) < MIN_FIT_FRAMES:
        return rejected(f"only {len(flight.t)} flight frames")
    params, rmse = fit_ballistic(flight.t, flight.along, flight.lateral, flight.height)
    if not np.all(np.isfinite(np.concatenate([params["along"], params["height"]]))):
        return rejected("fit failed")
    reason = check_flight(params, rmse)
    if reason:
        return rejected(reason)
    measurements = _derived(params)
    measurements.update(fit_rmse=rmse, frames=len(flight.t), has_lateral=flight.has_lateral)
    return ((params, measurements), None) if return_reason else (params, measurements)


# ---------------------------------------------------------------------------
# 2. Reference from made NBA free throws
# ---------------------------------------------------------------------------
REFERENCE_QUANTITIES = ["launch_angle_deg", "entry_angle_deg", "depth", "lateral", "apex_height", "release_speed"]
SPREAD_QUANTITIES = ["launch_angle_deg", "release_speed", "depth"]


def build_reference(trajectories, min_shots_per_shooter=20):
    """Percentiles of made shots + the typical within-shooter spread (from NBA data)."""
    rows = []
    for trajectory in trajectories:
        measured = measure_shot(trajectory)
        if measured is None:
            continue
        rows.append(dict(measured[1], made=trajectory.made, shooter_id=trajectory.meta.get("shooter_id", -1)))
    table = pd.DataFrame(rows)
    made = table[table["made"] == 1]
    reference = {"shots": int(len(table)), "made_shots": int(len(made)), "made_rate": float(table["made"].mean()),
                 "made_percentiles": {}, "shooter_spread": {}}
    for quantity in REFERENCE_QUANTITIES:
        values = made[quantity].dropna()
        reference["made_percentiles"][quantity] = {f"p{q}": float(np.percentile(values, q)) for q in (10, 25, 50, 75, 90)}
    reference["outside_share"] = {}
    for quantity in ("depth", "lateral"):
        band = reference["made_percentiles"][quantity]
        values = table[quantity].dropna()
        reference["outside_share"][quantity] = float(((values > band["p90"]) | (values < band["p10"])).mean())
    regular = table.groupby("shooter_id").filter(lambda group: len(group) >= min_shots_per_shooter)
    for quantity in SPREAD_QUANTITIES:
        spreads = regular.groupby("shooter_id")[quantity].std().dropna()
        reference["shooter_spread"][quantity] = {"median_std": float(spreads.median()), "shooters": int(len(spreads))}
    return reference, table


def load_reference(path=REFERENCE_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run scripts/build_shooting_reference.py first")
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# 4. "What if" re-simulation
# ---------------------------------------------------------------------------
def simulate(params, has_lateral, obs_time=SIMULATION_OBS_TIME_S):
    """A clean trajectory (SportVU frame times) from parabola parameters."""
    times = np.arange(0.0, obs_time + 1e-9, SIMULATION_STEP_S)
    along, lateral, height = evaluate_ballistic(params, times)
    if not has_lateral:
        lateral = np.full_like(times, np.nan)
    return Trajectory(times, along, lateral, height)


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
            before.append(classifier.predict_trajectory(simulate(shot.params, has_lateral), SIMULATION_OBS_TIME_S)[0])
            after.append(classifier.predict_trajectory(simulate(fixed, has_lateral), SIMULATION_OBS_TIME_S)[0])
        if before:
            results[name] = (float(np.mean(before)), float(np.mean(after)), len(before))
    return results


# ---------------------------------------------------------------------------
# 3 + 5. Diagnose and write
# ---------------------------------------------------------------------------
@dataclass
class Shot:
    shot_id: str
    params: dict
    measurements: dict
    made: int = -1                   # observed outcome: 1 / 0 / -1 unknown
    p_made: float = np.nan           # classifier at the decision time (live prediction)


@dataclass
class Finding:
    key: str                         # depth / arc / lateral / consistency
    title: str
    detail: str
    gain: float = np.nan             # P(made) gain if fixed (what-if), NaN for spread findings
    extra: dict = field(default_factory=dict)


def _range_text(percentiles, unit, digits=0):
    return f"{percentiles['p25']:.{digits}f}-{percentiles['p75']:.{digits}f}{unit}"


PLACEMENT_TEXT = {
    # quantity: (positive side, negative side, tip for the positive side, tip for the negative side, cm label)
    "depth": ("short", "long", "add a little power (legs), keep the same arc",
              "take a little power off, keep the same arc", "front / back"),
    "lateral": ("left", "right", "aim a little more to the right: feet, elbow and follow-through at the rim",
                "aim a little more to the left: feet, elbow and follow-through at the rim", "left / right"),
}


def _placement_findings(values, reference, quantity, force=False):
    """
    Where the ball comes down (depth or left/right), two rules:
      bias    - the session median is outside the middle 50 % of made NBA shots
      scatter - clearly more shots fall outside the made 10-90 % band than for
                NBA shots in general (reference "outside_share")
    force=True lowers the scatter bar to the NBA share itself (used when the
    model's what-if says fixing it would help a lot): still never reported
    for a shooter who is already better than NBA shots in general.
    """
    if len(values) == 0:
        return []
    band = reference["made_percentiles"][quantity]
    positive, negative, tip_positive, tip_negative, axis_label = PLACEMENT_TEXT[quantity]
    mean = float(values.median())                  # robust: one odd shot must not move the typical value
    positive_share = float((values > band["p90"]).mean())
    negative_share = float((values < band["p10"]).mean())
    outside = positive_share + negative_share
    typical = reference["outside_share"][quantity]
    counts = (f"{positive_share:.0%} of your shots were clearly {positive}, {negative_share:.0%} clearly {negative} "
              f"(NBA shots overall: {typical:.0%} outside the made range)")
    extra = {"mean_m": mean, f"{positive}_share": positive_share, f"{negative}_share": negative_share}
    reference_text = f"made NBA free throws: {band['p25'] * 100:+.0f} to {band['p75'] * 100:+.0f} cm"

    if mean > band["p75"] or mean < band["p25"]:
        side, tip = (positive, tip_positive) if mean > band["p75"] else (negative, tip_negative)
        return [Finding(quantity, f"Too {side}" if quantity == "depth" else f"Drifting {side}",
                        f"Typically (median) {abs(mean) * 100:.0f} cm {side} ({axis_label}; {reference_text}). "
                        f"{counts}. Tip: {tip}.", extra=extra)]
    if outside >= (typical if force else max(SCATTER_MIN_SHARE, SCATTER_FACTOR * typical)):
        if positive_share >= 2 * negative_share:
            title, tip = f"Often {positive}", tip_positive
        elif negative_share >= 2 * positive_share:
            title, tip = f"Often {negative}", tip_negative
        else:
            title, tip = f"Scattered {axis_label}", "the typical shot is fine, the shots are not repeatable - slow, identical routine"
        return [Finding(quantity, title, f"The typical shot is fine ({mean * 100:+.0f} cm), but {counts}. Tip: {tip}.",
                        extra=extra)]
    return []


def diagnose(shots, reference, gains):
    """Rule-based findings; thresholds come from the NBA reference."""
    table = pd.DataFrame([shot.measurements for shot in shots])
    targets = reference["made_percentiles"]
    findings = []

    for quantity in ("depth", "lateral"):
        found = _placement_findings(table[quantity].dropna(), reference, quantity)
        if not found and quantity in gains and gains[quantity][1] - gains[quantity][0] >= MODEL_FLAG_GAIN:
            found = _placement_findings(table[quantity].dropna(), reference, quantity, force=True)
        findings += found
    entry = table["entry_angle_deg"].dropna()
    if len(entry):
        mean_entry, band = entry.median(), targets["entry_angle_deg"]
        if mean_entry < band["p25"] or mean_entry > band["p75"]:
            flat = mean_entry < band["p25"]
            findings.append(Finding(
                "arc", "Arc too flat" if flat else "Arc too high",
                f"Typical (median) entry angle {mean_entry:.0f} deg (made NBA free throws: {_range_text(band, ' deg')}). "
                + ("A flat ball sees a smaller opening of the rim. Tip: release a bit higher / more upward."
                   if flat else "A very high arc needs more power and is harder to control. Tip: flatten slightly."),
                extra={"mean_entry_angle_deg": float(mean_entry)}))

    spread_notes = []
    for quantity, label, unit, scale, digits in [("launch_angle_deg", "launch angle", " deg", 1.0, 1),
                                                 ("release_speed", "release speed", " m/s", 1.0, 2),
                                                 ("depth", "depth", " cm", 100.0, 0)]:
        values = table[quantity].dropna()
        typical = reference["shooter_spread"][quantity]["median_std"]
        if len(values) >= 3 and values.std() > SPREAD_FACTOR * typical:
            spread_notes.append(f"{label} varies by +-{values.std() * scale:.{digits}f}{unit} "
                                f"(a typical NBA shooter: +-{typical * scale:.{digits}f}{unit})")
    if spread_notes:
        findings.append(Finding("consistency", "Inconsistent release",
                                "; ".join(spread_notes) + ". Tip: repeat the same routine and rhythm every shot."))

    for finding in findings:
        if finding.key in gains:
            before, after, _ = gains[finding.key]
            finding.gain = after - before
    # Fixes with a measured gain first (largest first), then the rest.
    findings.sort(key=lambda finding: -finding.gain if np.isfinite(finding.gain) else np.inf)
    return findings


def make_report(shots, classifier, reference):
    """All numbers of the report as one dict (also written to report.json)."""
    gains = what_if(shots, classifier, reference)
    findings = diagnose(shots, reference, gains)
    table = pd.DataFrame([dict(shot_id=shot.shot_id, made=shot.made, p_made=shot.p_made, **shot.measurements)
                          for shot in shots])
    known = table[table["made"] >= 0]
    return {
        "shots": len(shots),
        "made": int((known["made"] == 1).sum()) if len(known) else None,
        "shots_with_outcome": int(len(known)),
        "has_lateral": bool(table["has_lateral"].any()) if len(table) else False,
        "trends_reliable": len(shots) >= MIN_SHOTS_FOR_TRENDS,
        "means": {quantity: float(table[quantity].median()) if table[quantity].notna().any() else float("nan")
                  for quantity in REFERENCE_QUANTITIES if quantity in table},
        "what_if": {name: {"p_before": before, "p_after": after, "gain": after - before, "shots": count}
                    for name, (before, after, count) in gains.items()},
        "findings": [{"key": finding.key, "title": finding.title, "detail": finding.detail,
                      "gain": None if not np.isfinite(finding.gain) else finding.gain, **finding.extra}
                     for finding in findings],
        "shot_table": table,
    }


def report_markdown(report, reference, figure_names=()):
    """Human-readable report."""
    lines = ["# Shooting report", ""]
    made_text = (f"{report['made']} / {report['shots_with_outcome']} made" if report["shots_with_outcome"]
                 else "outcomes unknown")
    lines += [f"**{report['shots']} shots analysed** ({made_text}). "
              + ("Side + behind camera (left/right measured)." if report["has_lateral"]
                 else "Side camera only: left/right cannot be measured.")]
    if not report["trends_reliable"]:
        lines += ["", f"> Only {report['shots']} shots: the trends below are uncertain. "
                      f"Record at least {MIN_SHOTS_FOR_TRENDS} shots for a reliable picture."]

    known = report["shots_with_outcome"]
    if known >= MIN_SHOTS_FOR_TRENDS and report["made"] / known >= GOOD_SESSION_RATE:
        lines += ["", f"You made {report['made'] / known:.0%} of your shots - above a typical NBA free-throw "
                      f"percentage ({reference['made_rate']:.0%}). The points below are fine-tuning."]
    lines += ["", "## What to work on (most important first)", ""]
    recommended = [finding for finding in report["findings"]
                   if finding["gain"] is None or finding["gain"] >= MIN_GAIN_TO_RECOMMEND]
    if not recommended:
        lines += ["Nothing stands out: your average shot is inside the range of made NBA free throws. "
                  "Keep the routine consistent."]
    for rank, finding in enumerate(recommended, start=1):
        gain_text = (f" - fixing this alone: P(made) {finding['gain'] * 100:+.0f} %p (model what-if)"
                     if finding["gain"] is not None else "")
        lines += [f"{rank}. **{finding['title']}**{gain_text}  ", f"   {finding['detail']}"]

    targets = reference["made_percentiles"]
    means = report["means"]
    lines += ["", "## Your typical shot vs. made NBA free throws", "",
              "| | You (median) | Made NBA free throws (middle 50 %) |", "|---|---|---|",
              f"| Entry angle | {means['entry_angle_deg']:.1f} deg | {_range_text(targets['entry_angle_deg'], ' deg', 1)} |",
              f"| Depth at rim height (+ short / - long) | {means['depth'] * 100:+.0f} cm | "
              f"{targets['depth']['p25'] * 100:+.0f} to {targets['depth']['p75'] * 100:+.0f} cm |"]
    if report["has_lateral"]:
        lines += [f"| Left (+) / right (-) at rim height | {means['lateral'] * 100:+.0f} cm | "
                  f"{targets['lateral']['p25'] * 100:+.0f} to {targets['lateral']['p75'] * 100:+.0f} cm |"]
    lines += [f"| Launch angle (at 2.6 m height) | {means['launch_angle_deg']:.1f} deg | "
              f"{_range_text(targets['launch_angle_deg'], ' deg', 1)} (depends on your height) |",
              f"| Apex height | {means['apex_height']:.2f} m | {_range_text(targets['apex_height'], ' m', 2)} |", ""]

    if report["what_if"]:
        lines += ["## What if (model)", "",
                  "Each shot is re-simulated with one thing changed to the made-NBA median, "
                  "and the trained classifier scores it.", "",
                  "| Change | Mean P(made) before | after | Shots |", "|---|---|---|---|"]
        names = {"depth": "Depth to the made median (power)", "arc": "Entry angle to the made median (arc)",
                 "lateral": "Left/right to the center (aim)"}
        for name, values in report["what_if"].items():
            lines += [f"| {names[name]} | {values['p_before']:.2f} | {values['p_after']:.2f} | {values['shots']} |"]
        lines += [""]

    lines += ["## Shots", "", "| Shot | Outcome | P(made) live | Entry angle | Depth | Left/right |",
              "|---|---|---|---|---|---|"]
    for row in report["shot_table"].itertuples():
        outcome = {1: "made", 0: "missed"}.get(row.made, "?")
        lateral_text = f"{row.lateral * 100:+.0f} cm" if np.isfinite(row.lateral) else "-"
        p_text = f"{row.p_made:.2f}" if np.isfinite(row.p_made) else "-"
        lines += [f"| {row.shot_id} | {outcome} | {p_text} | {row.entry_angle_deg:.1f} deg | "
                  f"{row.depth * 100:+.0f} cm | {lateral_text} |"]
    for name in figure_names:
        lines += ["", f"![{Path(name).stem}]({name})"]
    lines += ["", "---", "Measured from the ball trajectory (physics); ranges from "
              f"{reference['made_shots']} made NBA free throws; ranking by the trained classifier's what-if."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_report_figures(report, shots, reference, output_dir):
    """Rim top view of where each shot came down + side view of the arcs. Returns file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.constants import RIM_RADIUS_M
    from src.visualize import GRID, MADE_COLOR, MISSED_COLOR, TEXT_SECONDARY

    output_dir = Path(output_dir)
    table = report["shot_table"]
    targets = reference["made_percentiles"]
    names = []

    # (a) Where the ball came down at rim height (top view of the rim).
    figure, axis = plt.subplots(figsize=(5.2, 5.2))
    axis.add_patch(plt.Circle((0, 0), RIM_RADIUS_M * 100, fill=False, color=TEXT_SECONDARY, lw=2))
    band_depth = (targets["depth"]["p25"] * 100, targets["depth"]["p75"] * 100)
    band_lateral = (targets["lateral"]["p25"] * 100, targets["lateral"]["p75"] * 100)
    axis.add_patch(plt.Rectangle((band_lateral[0], band_depth[0]), band_lateral[1] - band_lateral[0],
                                 band_depth[1] - band_depth[0], color=GRID, zorder=0,
                                 label="made NBA free throws (middle 50 %)"))
    lateral = table["lateral"].fillna(0.0) * 100
    for outcome, color, marker, label in [(1, MADE_COLOR, "o", "made"), (0, MISSED_COLOR, "X", "missed"),
                                          (-1, TEXT_SECONDARY, "s", "unknown")]:
        rows = table["made"] == outcome
        if rows.any():
            axis.scatter(lateral[rows], table.loc[rows, "depth"] * 100, s=60, color=color, marker=marker,
                         edgecolor="white", linewidth=1.5, label=label, zorder=3)
    limit = max(40, float(np.nanmax(np.abs(np.r_[table["depth"] * 100, lateral]))) + 8)
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
             xlabel="left (+) / right (-) at rim height (cm)" + ("" if report["has_lateral"] else " - not measured"),
             ylabel="depth at rim height (cm)\n+ short / - long")
    axis.invert_xaxis()                             # as seen by the shooter: their left on the left
    axis.axhline(0, color=GRID, lw=1, zorder=1)
    axis.axvline(0, color=GRID, lw=1, zorder=1)
    axis.set_title("Where the ball came down (shooter's view)", loc="left")
    axis.legend(loc="upper right", fontsize=8, frameon=False)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    figure.tight_layout()
    names.append("rim_top_view.png")
    figure.savefig(output_dir / names[-1], dpi=150)
    plt.close(figure)

    # (b) Side view of the fitted arcs.
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    for shot in shots:
        entry_time = rim_crossing_time(shot.params)
        end = entry_time + 0.05 if np.isfinite(entry_time) else 1.0
        times = np.linspace(0, end, 80)
        along, _, height = evaluate_ballistic(shot.params, times)
        color = {1: MADE_COLOR, 0: MISSED_COLOR}.get(shot.made, TEXT_SECONDARY)
        axis.plot(along, height, color=color, lw=1.6, alpha=0.8)
    axis.plot([-RIM_RADIUS_M, RIM_RADIUS_M], [RIM_HEIGHT_M] * 2, color=TEXT_SECONDARY, lw=4, solid_capstyle="round")
    axis.axhspan(targets["apex_height"]["p25"], targets["apex_height"]["p75"], color=GRID, zorder=0,
                 label="apex of made NBA free throws (middle 50 %)")
    axis.plot([], [], color=MADE_COLOR, label="made")
    axis.plot([], [], color=MISSED_COLOR, label="missed")
    axis.invert_xaxis()
    axis.set(xlabel="distance to the rim center (m)", ylabel="height (m)")
    axis.set_title("Your arcs (fitted)", loc="left")
    axis.legend(loc="lower right", fontsize=8, frameon=False)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    figure.tight_layout()
    names.append("arcs_side_view.png")
    figure.savefig(output_dir / names[-1], dpi=150)
    plt.close(figure)
    return names


def write_report(shots, classifier, output_dir, reference=None):
    """Make the report, write report.md / report.json / shots.csv / figures. Returns the report dict."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = reference or load_reference()
    report = make_report(shots, classifier, reference)
    figures = plot_report_figures(report, shots, reference, output_dir)
    (output_dir / "report.md").write_text(report_markdown(report, reference, figures))
    report["shot_table"].to_csv(output_dir / "shots.csv", index=False)
    serializable = {key: value for key, value in report.items() if key != "shot_table"}
    (output_dir / "report.json").write_text(json.dumps(serializable, indent=2, default=float))
    return report
