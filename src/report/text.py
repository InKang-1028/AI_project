"""
5. Text: the report as plain text (report.txt). Numbers are filled into fixed sentences.
"""

from pathlib import Path

import numpy as np

from src.report.diagnose import MIN_SHOTS_FOR_TRENDS, _range_text


MIN_GAIN_TO_RECOMMEND = 0.02         # P(made) gain below 2 %p is not worth a tip

GOOD_SESSION_RATE = 0.85             # made share above this -> the report says the tips are fine-tuning

def _summary_lines(report, reference):
    """Two or three sentences on top: the session in short."""
    known, made = report["shots_with_outcome"], report["made"]
    lines = []
    if known:
        lines.append(f"Made {made}/{known} ({made / known:.0%}). The NBA free-throw average is {reference['made_rate']:.0%}.")
        if made:
            lines.append(f"Clean makes (no rim touched): {report['clean_made']}; made off the rim: {made - report['clean_made']}.")
    if report["backboard"]:
        lines.append(f"Shots that hit the backboard: {report['backboard']}. A free throw should go straight into the rim.")
    recommended = [f for f in report["findings"] if f["gain"] is None or f["gain"] >= MIN_GAIN_TO_RECOMMEND]
    if recommended:
        top = recommended[0]
        gain = f" (fixing it: about {top['gain'] * 100:+.0f} %p make probability, model estimate)" if top["gain"] is not None else ""
        lines.append(f"Fix first: **{top['title']}**{gain}.")
    shaky = [row["label"] for row in report["consistency"] if row["grade"] == "shaky"]
    if shaky:
        lines.append(f"Consistency: clearly less steady than an NBA shooter - {', '.join(shaky).lower()}.")
    elif report["consistency"]:
        lines.append("Consistency: the release is as steady as an NBA shooter's.")
    return lines

def report_markdown(report, reference, figure_names=()):
    """Human-readable report (markdown)."""
    lines = ["# Shooting report", ""]
    made_text = (f"made {report['made']} / {report['shots_with_outcome']}" if report["shots_with_outcome"]
                 else "outcomes unknown")
    lines += [f"**{report['shots']} shots analysed** ({made_text}). "
              + ("Side + behind camera (left/right measured)." if report["has_lateral"]
                 else "Side camera only: left/right cannot be measured.")]
    if not report["trends_reliable"]:
        lines += ["", f"> Only {report['shots']} shots: the trends below are uncertain. "
                      f"Record at least {MIN_SHOTS_FOR_TRENDS} shots for reliable results."]
    lines += ["", "## Summary", ""] + [f"- {line}" for line in _summary_lines(report, reference)]

    known = report["shots_with_outcome"]
    if known >= MIN_SHOTS_FOR_TRENDS and report["made"] / known >= GOOD_SESSION_RATE:
        lines += ["", f"Made rate {report['made'] / known:.0%}, above the NBA free-throw average "
                      f"({reference['made_rate']:.0%}). The points below are fine-tuning."]
    lines += ["", "## What to fix (most important first)", ""]
    recommended = [finding for finding in report["findings"]
                   if finding["gain"] is None or finding["gain"] >= MIN_GAIN_TO_RECOMMEND]
    if not recommended:
        lines += ["Nothing stands out: the typical shot is inside the range of made NBA free throws. Keep the routine."]
    for rank, finding in enumerate(recommended, start=1):
        gain_text = (f" - fixing only this: {finding['gain'] * 100:+.0f} %p make probability (model estimate)"
                     if finding["gain"] is not None else "")
        lines += [f"{rank}. **{finding['title']}**{gain_text}  ", f"   {finding['detail']}"]

    targets = reference["made_percentiles"]
    means = report["means"]
    lines += ["", "## My typical shot vs made NBA free throws", "",
              "| | Me (median) | Made NBA free throws (middle 50 %) |", "|---|---|---|",
              f"| Entry angle | {means['entry_angle_deg']:.1f}° | {_range_text(targets['entry_angle_deg'], '°', 1)} |",
              f"| Front/back at rim height (+short / -long) | {means['depth'] * 100:+.0f} cm | "
              f"{targets['depth']['p25'] * 100:+.0f} to {targets['depth']['p75'] * 100:+.0f} cm |"]
    if report["has_lateral"]:
        lines += [f"| Left/right at rim height (+left / -right) | {means['lateral'] * 100:+.0f} cm | "
                  f"{targets['lateral']['p25'] * 100:+.0f} to {targets['lateral']['p75'] * 100:+.0f} cm |"]
    lines += [f"| Launch angle (at 2.6 m height) | {means['launch_angle_deg']:.1f}° | "
              f"{_range_text(targets['launch_angle_deg'], '°', 1)} (depends on height) |",
              f"| Apex height | {means['apex_height']:.2f} m | {_range_text(targets['apex_height'], ' m', 2)} |", ""]

    if report["consistency"]:
        lines += ["## Consistency (how alike the shots are)", "",
                  "| | My spread (std) | Typical NBA shooter | Grade |", "|---|---|---|---|"]
        for row in report["consistency"]:
            digits, unit = row["digits"], row["unit"]
            lines += [f"| {row['label']} | ±{row['std']:.{digits}f}{unit} | ±{row['nba_std']:.{digits}f}{unit} | "
                      f"{row['grade']} ({row['ratio']:.1f}x) |"]
        lines += [""]

    if report["made_vs_missed"]:
        lines += ["## Made vs missed shots (this session)", "",
                  "Same shooter, made against missed: a large difference is what decided this session.", "",
                  "| | Made (median) | Missed (median) | Distance from center: made / missed |", "|---|---|---|---|"]
        for row in report["made_vs_missed"]:
            digits, unit = row["digits"], row["unit"]
            distance = (f"{row['made_abs']:.{digits}f} / {row['missed_abs']:.{digits}f}{unit}"
                        if row["quantity"] in ("depth", "lateral") else "")
            lines += [f"| {row['label']} | {row['made']:+.{digits}f}{unit} | {row['missed']:+.{digits}f}{unit} | "
                      f"{distance} |" if row["quantity"] in ("depth", "lateral") else
                      f"| {row['label']} | {row['made']:.{digits}f}{unit} | {row['missed']:.{digits}f}{unit} | |"]
        lines += [""]

    if report["trend"]:
        lines += ["## Session flow (early / middle / late)", "",
                  "| Part | Shots | Made | Launch angle | Front/back | Front/back error | Left/right |",
                  "|---|---|---|---|---|---|---|"]
        for row in report["trend"]:
            rate = f"{row['made_rate']:.0%}" if np.isfinite(row["made_rate"]) else "-"
            lateral = f"{row['lateral_cm']:+.0f} cm" if np.isfinite(row["lateral_cm"]) else "-"
            lines += [f"| {row['part']} | {row['shots']} | {rate} | {row['launch_angle_deg']:.1f}° | "
                      f"{row['depth_cm']:+.0f} cm | {row['abs_depth_cm']:.0f} cm | {lateral} |"]
        lines += [""]

    if report["what_if"]:
        lines += ["## What if (model)", "",
                  "Each shot is flown again with one thing set to the median of made NBA free throws, "
                  "and the trained classifier scores it.", "",
                  "| Changed | Mean make probability before | After | Shots |", "|---|---|---|---|"]
        names = {"depth": "front/back to the median (power)", "arc": "entry angle to the median (arc)",
                 "lateral": "left/right to the center (aim)"}
        for name, values in report["what_if"].items():
            lines += [f"| {names[name]} | {values['p_before']:.2f} | {values['p_after']:.2f} | {values['shots']} |"]
        lines += [""]

    lines += ["## Shot by shot", "", "| Shot | Outcome | P(made) | Entry angle | Front/back | Left/right | Feedback |",
              "|---|---|---|---|---|---|---|"]
    for row in report["shot_table"].itertuples():
        outcome = {1: "made", 0: "missed"}.get(row.made, "?")
        lateral_text = f"{row.lateral * 100:+.0f} cm" if np.isfinite(row.lateral) else "-"
        p_text = f"{row.p_made:.2f}" if np.isfinite(row.p_made) else "-"
        depth_text = "backboard" if row.backboard else f"{row.depth * 100:+.0f} cm"
        lines += [f"| {row.shot_id} | {outcome} | {p_text} | {row.entry_angle_deg:.1f}° | "
                  f"{depth_text} | {lateral_text} | {row.feedback} |"]
    for name in figure_names:
        lines += ["", f"![{Path(name).stem}]({name})"]
    lines += ["", "---",
              "Measured from the ball's flight (physics). Reference ranges: "
              f"{reference['made_shots']} made NBA free throws. Order of the fixes: the trained classifier's what-if. "
              "P(made) is the classifier's value from the arrival point and entry angle, measured on the flight "
              "before the ball can touch the rim (0 when it arrives more than 40 cm from the rim center "
              "without hitting the backboard)."]
    return "\n".join(lines) + "\n"

def _display_width(text):
    """Terminal columns of a string (wide characters take two)."""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)

def _pad(text, width):
    return text + " " * (width - _display_width(text))

def report_text(markdown):
    """
    The report as plain text (report.txt): headings underlined, tables as
    aligned columns, no markdown marks. Built from the same lines as the markdown.
    """
    import re

    def plain(text):
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        return re.sub(r"!\[[^\]]*\]\(([^)]+)\)", r"Figure: \1", text)

    out, table = [], []

    def flush():
        if not table:
            return
        rows = [[plain(cell.strip()) for cell in line.strip().strip("|").split("|")] for line in table
                if not re.fullmatch(r"\|?[\s\-|:]+\|?", line.strip())]
        widths = [max(_display_width(row[i]) for row in rows if i < len(row)) for i in range(len(rows[0]))]
        for index, row in enumerate(rows):
            out.append("  " + "  ".join(_pad(cell, width) for cell, width in zip(row, widths)).rstrip())
            if index == 0:
                out.append("  " + "  ".join("-" * width for width in widths))
        table.clear()

    for line in markdown.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        if line.startswith("# "):
            title = plain(line[2:])
            out += [title, "=" * _display_width(title)]
        elif line.startswith("## "):
            title = plain(line[3:])
            out += ["", f"[{title}]", "-" * (_display_width(title) + 2)]
        elif line.startswith("> "):
            out.append("Note: " + plain(line[2:]))
        elif line.strip() == "---":
            out.append("")
        else:
            out.append(plain(line).rstrip())
    flush()
    return "\n".join(out).strip() + "\n"
