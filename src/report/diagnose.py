"""
4. Diagnose (rules): findings from the session median / spread vs the NBA reference, plus
per-shot feedback, consistency, made vs missed and the session flow. make_report() collects
all numbers of the report.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.report.reference import REFERENCE_QUANTITIES
from src.report.what_if import what_if


MIN_SHOTS_FOR_TRENDS = 8             # below this the report says the trends are uncertain

SPREAD_FACTOR = 1.5                  # spread > 1.5 x the typical NBA shooter's spread -> finding

SCATTER_FACTOR = 1.5                 # share outside the made 10-90 % band > 1.5 x the NBA share -> finding

SCATTER_MIN_SHARE = 0.30

MODEL_FLAG_GAIN = 0.05               # what-if gain this large -> reported even if no rule fired

@dataclass
class Shot:
    shot_id: str
    params: dict
    measurements: dict
    made: int = -1                   # observed outcome: 1 / 0 / -1 unknown
    p_made: float = np.nan           # classifier on the flight before the rim

@dataclass
class Finding:
    key: str                         # depth / arc / lateral / consistency
    title: str
    detail: str
    gain: float = np.nan             # P(made) gain if fixed (what-if), NaN for spread findings
    extra: dict = field(default_factory=dict)

def _range_text(percentiles, unit, digits=0):
    return f"{percentiles['p25']:.{digits}f} to {percentiles['p75']:.{digits}f}{unit}"

PLACEMENT_TEXT = {
    # quantity: (positive side, negative side, tip for the positive side, tip for the negative side, axis label)
    "depth": ("short", "long", "use a little more leg drive and keep the same arc",
              "use a little less power and keep the same arc", "front/back"),
    "lateral": ("left", "right", "aim slightly to the right: toes, elbow and follow-through toward the rim",
                "aim slightly to the left: toes, elbow and follow-through toward the rim", "left/right"),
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
    counts = (f"{positive_share:.0%} of the shots clearly {positive}, {negative_share:.0%} clearly {negative} "
              f"(all NBA free throws: {typical:.0%} outside the made range)")
    extra = {"mean_m": mean, "positive_share": positive_share, "negative_share": negative_share}
    reference_text = f"made NBA free throws: {band['p25'] * 100:+.0f} to {band['p75'] * 100:+.0f} cm"

    if mean > band["p75"] or mean < band["p25"]:
        side, tip = (positive, tip_positive) if mean > band["p75"] else (negative, tip_negative)
        title = f"Mostly {side}" if quantity == "depth" else f"Biased to the {side}"
        return [Finding(quantity, title,
                        f"Typically (median) {abs(mean) * 100:.0f} cm {side} ({axis_label}; {reference_text}). "
                        f"{counts}. Tip: {tip}.", extra=extra)]
    if outside >= (typical if force else max(SCATTER_MIN_SHARE, SCATTER_FACTOR * typical)):
        if positive_share >= 2 * negative_share:
            title, tip = f"Often {positive}", tip_positive
        elif negative_share >= 2 * positive_share:
            title, tip = f"Often {negative}", tip_negative
        else:
            title, tip = f"Scattered {axis_label}", "slow down and use the same routine every time"
        return [Finding(quantity, title, f"The typical shot is fine ({mean * 100:+.0f} cm), but {counts}. Tip: {tip}.",
                        extra=extra)]
    return []

SPREAD_LABELS = [("launch_angle_deg", "Launch angle", "°", 1.0, 1), ("release_speed", "Release speed", " m/s", 1.0, 2),
                 ("depth", "Front/back position", " cm", 100.0, 0)]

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
                f"Typical (median) entry angle {mean_entry:.0f}° (made NBA free throws: {_range_text(band, '°')}). "
                + ("A flat ball sees a smaller opening of the rim. Tip: push the ball a little higher."
                   if flat else "A very high arc takes more power and is harder to control. Tip: lower it a little."),
                extra={"mean_entry_angle_deg": float(mean_entry)}))

    spread_notes = []
    for quantity, label, unit, scale, digits in SPREAD_LABELS:
        values = table[quantity].dropna()
        typical = reference["shooter_spread"][quantity]["median_std"]
        if len(values) >= 3 and values.std() > SPREAD_FACTOR * typical:
            spread_notes.append(f"{label} ±{values.std() * scale:.{digits}f}{unit} "
                                f"(typical NBA shooter ±{typical * scale:.{digits}f}{unit})")
    if spread_notes:
        findings.append(Finding("consistency", "Release not consistent",
                                ", ".join(spread_notes) + ". Tip: same routine and rhythm on every shot."))

    for finding in findings:
        if finding.key in gains:
            before, after, _ = gains[finding.key]
            finding.gain = after - before
    # Fixes with a measured gain first (largest first), then the rest.
    findings.sort(key=lambda finding: -finding.gain if np.isfinite(finding.gain) else np.inf)
    return findings

def shot_feedback(row, reference):
    """Short notes for one shot: what was outside the made-NBA range (10-90 %)."""
    targets = reference["made_percentiles"]
    notes = []
    depth = row["depth"]
    if row.get("backboard", False):
        notes.append("hit the backboard")
    elif np.isfinite(depth):
        if depth > targets["depth"]["p90"]:
            notes.append(f"{depth * 100:.0f} cm short")
        elif depth < targets["depth"]["p10"]:
            notes.append(f"{-depth * 100:.0f} cm long")
    lateral = row.get("lateral", np.nan)
    if np.isfinite(lateral):
        if lateral > targets["lateral"]["p90"]:
            notes.append(f"{lateral * 100:.0f} cm left")
        elif lateral < targets["lateral"]["p10"]:
            notes.append(f"{-lateral * 100:.0f} cm right")
    entry = row["entry_angle_deg"]
    if np.isfinite(entry):
        if entry < targets["entry_angle_deg"]["p10"]:
            notes.append(f"flat arc ({entry:.0f}°)")
        elif entry > targets["entry_angle_deg"]["p90"]:
            notes.append(f"high arc ({entry:.0f}°)")
    if row.get("clean", False):
        notes.insert(0, "clean")
    return ", ".join(notes) if notes else "good shot (inside the made range)"

def consistency_table(table, reference):
    """Session spread (std) of the release vs a typical NBA shooter -> rows for the report."""
    rows = []
    for quantity, label, unit, scale, digits in SPREAD_LABELS:
        values = table[quantity].dropna()
        if len(values) < 3:
            continue
        typical = reference["shooter_spread"][quantity]["median_std"]
        ratio = values.std() / typical
        grade = "good" if ratio <= 1.2 else ("fair" if ratio <= SPREAD_FACTOR else "shaky")
        rows.append({"quantity": quantity, "label": label, "std": float(values.std() * scale),
                     "nba_std": float(typical * scale), "ratio": float(ratio), "grade": grade,
                     "unit": unit, "digits": digits})
    return rows

COMPARE_QUANTITIES = [("launch_angle_deg", "Launch angle", "°", 1.0, 1), ("release_speed", "Release speed", " m/s", 1.0, 2),
                      ("apex_height", "Apex height", " m", 1.0, 2), ("entry_angle_deg", "Entry angle", "°", 1.0, 1),
                      ("depth", "Front/back (+short/-long)", " cm", 100.0, 0),
                      ("lateral", "Left/right (+left/-right)", " cm", 100.0, 0)]

MIN_SHOTS_PER_OUTCOME = 3

def made_vs_missed(table):
    """Medians of the session's made and missed shots (only with enough of each)."""
    made, missed = table[table["made"] == 1], table[table["made"] == 0]
    if len(made) < MIN_SHOTS_PER_OUTCOME or len(missed) < MIN_SHOTS_PER_OUTCOME:
        return []
    rows = []
    for quantity, label, unit, scale, digits in COMPARE_QUANTITIES:
        if quantity not in table or not table[quantity].notna().any():
            continue
        rows.append({"quantity": quantity, "label": label, "made": float(made[quantity].median() * scale),
                     "missed": float(missed[quantity].median() * scale), "unit": unit, "digits": digits,
                     # |miss| for placements: how far from the center, not the signed mean
                     "made_abs": float(made[quantity].abs().median() * scale),
                     "missed_abs": float(missed[quantity].abs().median() * scale)})
    return rows

def session_trend(table, parts=3):
    """Session split in order into early / middle / late: medians and made rate per part."""
    if len(table) < 3 * parts:
        return []
    names = ["early", "middle", "late"] if parts == 3 else [f"part {i + 1}" for i in range(parts)]
    rows = []
    for name, part in zip(names, np.array_split(table.reset_index(drop=True), parts)):
        known = part[part["made"] >= 0]
        rows.append({"part": name, "shots": f"{part['shot_id'].iloc[0]}-{part['shot_id'].iloc[-1]}",
                     "made_rate": float((known["made"] == 1).mean()) if len(known) else float("nan"),
                     "launch_angle_deg": float(part["launch_angle_deg"].median()),
                     "depth_cm": float(part["depth"].median() * 100),
                     "abs_depth_cm": float(part["depth"].abs().median() * 100),
                     "lateral_cm": float(part["lateral"].median() * 100) if part["lateral"].notna().any()
                     else float("nan")})
    return rows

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
        "clean_made": int((known["clean"] & (known["made"] == 1)).sum()) if len(known) else None,
        "backboard": int(table["backboard"].sum()) if len(table) else 0,
        "trends_reliable": len(shots) >= MIN_SHOTS_FOR_TRENDS,
        "means": {quantity: float(table[quantity].median()) if table[quantity].notna().any() else float("nan")
                  for quantity in REFERENCE_QUANTITIES if quantity in table},
        "what_if": {name: {"p_before": before, "p_after": after, "gain": after - before, "shots": count}
                    for name, (before, after, count) in gains.items()},
        "findings": [{"key": finding.key, "title": finding.title, "detail": finding.detail,
                      "gain": None if not np.isfinite(finding.gain) else finding.gain, **finding.extra}
                     for finding in findings],
        "consistency": consistency_table(table, reference),
        "made_vs_missed": made_vs_missed(table),
        "trend": session_trend(table),
        "shot_table": table.assign(feedback=[shot_feedback(row, reference) for _, row in table.iterrows()]),
    }
