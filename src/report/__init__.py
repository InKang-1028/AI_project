"""
Session shooting report.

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
from pathlib import Path

from src.report.diagnose import Shot, make_report
from src.report.figures import plot_report_figures
from src.report.measure import measure_shot
from src.report.reference import build_reference, load_reference
from src.report.text import report_markdown, report_text

__all__ = ["Shot", "build_reference", "load_reference", "measure_shot", "to_shot", "write_report"]


def write_report(shots, classifier, output_dir, reference=None):
    """Make the report, write report.txt / report.json / shots.csv / figures. Returns the report dict."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = reference or load_reference()
    report = make_report(shots, classifier, reference)
    figures = plot_report_figures(report, shots, reference, output_dir)
    (output_dir / "report.txt").write_text(report_text(report_markdown(report, reference, figures)), encoding="utf-8")
    report["shot_table"].to_csv(output_dir / "shots.csv", index=False)
    serializable = {key: value for key, value in report.items() if key != "shot_table"}
    (output_dir / "report.json").write_text(json.dumps(serializable, indent=2, default=float))
    return report


def to_shot(trajectory, classifier):
    """
    Trajectory -> Shot, or None if it cannot be measured. P(made) comes from the arrival
    classifier (src/model/arrival.py): where and how the ball reaches rim height, measured
    from the flight before the rim - nothing after the ball comes near the rim is used.
    """
    measured, reason = measure_shot(trajectory, return_reason=True)
    if measured is None:
        print(f"  {trajectory.shot_id}: skipped - {reason}")
        return None
    params, measurements = measured
    return Shot(trajectory.shot_id, params, measurements, made=int(trajectory.made),
                p_made=classifier.probability(measurements["depth"], measurements["lateral"],
                                              measurements["entry_angle_deg"], measurements["backboard"]))
