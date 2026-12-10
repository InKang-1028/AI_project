"""
5. Text: the report as Korean text (report.txt). Numbers are filled into fixed sentences.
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
        lines.append(f"성공 {made}/{known} ({made / known:.0%}). NBA 자유투 평균 성공률은 {reference['made_rate']:.0%}입니다.")
        if made:
            lines.append(f"클린 성공(림에 안 닿고 들어감) {report['clean_made']}개, 림에 맞고 들어감 {made - report['clean_made']}개.")
    if report["backboard"]:
        lines.append(f"백보드에 맞은 슛 {report['backboard']}개: 자유투는 백보드 없이 림 안으로 바로 넣어야 합니다.")
    recommended = [f for f in report["findings"] if f["gain"] is None or f["gain"] >= MIN_GAIN_TO_RECOMMEND]
    if recommended:
        top = recommended[0]
        gain = f" (고치면 성공 확률 약 {top['gain'] * 100:+.0f}%p, 모델 추정)" if top["gain"] is not None else ""
        lines.append(f"가장 먼저 고칠 점: **{top['title']}**{gain}.")
    shaky = [row["label"] for row in report["consistency"] if row["grade"] == "흔들림"]
    if shaky:
        lines.append(f"일관성: NBA 선수보다 크게 흔들리는 항목 - {', '.join(shaky)}.")
    elif report["consistency"]:
        lines.append("일관성: 릴리스가 NBA 선수 수준으로 일정합니다.")
    return lines

def report_markdown(report, reference, figure_names=()):
    """Human-readable report (Korean)."""
    lines = ["# 슈팅 리포트", ""]
    made_text = (f"성공 {report['made']} / {report['shots_with_outcome']}" if report["shots_with_outcome"]
                 else "결과 모름")
    lines += [f"**분석한 슛 {report['shots']}개** ({made_text}). "
              + ("옆 + 뒤 카메라 (좌우까지 측정)." if report["has_lateral"]
                 else "옆 카메라만: 좌우는 측정할 수 없습니다.")]
    if not report["trends_reliable"]:
        lines += ["", f"> 슛이 {report['shots']}개뿐이라 아래 경향은 불확실합니다. "
                      f"믿을 만한 결과를 위해 {MIN_SHOTS_FOR_TRENDS}개 이상 찍어 주세요."]
    lines += ["", "## 한눈에 보기", ""] + [f"- {line}" for line in _summary_lines(report, reference)]

    known = report["shots_with_outcome"]
    if known >= MIN_SHOTS_FOR_TRENDS and report["made"] / known >= GOOD_SESSION_RATE:
        lines += ["", f"성공률 {report['made'] / known:.0%}로 NBA 자유투 평균({reference['made_rate']:.0%})보다 높습니다. "
                      "아래 내용은 미세 조정입니다."]
    lines += ["", "## 고칠 점 (중요한 순서)", ""]
    recommended = [finding for finding in report["findings"]
                   if finding["gain"] is None or finding["gain"] >= MIN_GAIN_TO_RECOMMEND]
    if not recommended:
        lines += ["눈에 띄는 문제가 없습니다: 평균적인 슛이 성공한 NBA 자유투 범위 안에 있습니다. 지금 루틴을 유지하세요."]
    for rank, finding in enumerate(recommended, start=1):
        gain_text = (f" - 이것만 고쳐도 성공 확률 {finding['gain'] * 100:+.0f}%p (모델 추정)"
                     if finding["gain"] is not None else "")
        lines += [f"{rank}. **{finding['title']}**{gain_text}  ", f"   {finding['detail']}"]

    targets = reference["made_percentiles"]
    means = report["means"]
    lines += ["", "## 내 평균 슛 vs 성공한 NBA 자유투", "",
              "| | 나 (중앙값) | 성공한 NBA 자유투 (가운데 50 %) |", "|---|---|---|",
              f"| 진입각 | {means['entry_angle_deg']:.1f}° | {_range_text(targets['entry_angle_deg'], '°', 1)} |",
              f"| 림 높이에서 앞뒤 (+짧음 / -김) | {means['depth'] * 100:+.0f} cm | "
              f"{targets['depth']['p25'] * 100:+.0f} ~ {targets['depth']['p75'] * 100:+.0f} cm |"]
    if report["has_lateral"]:
        lines += [f"| 림 높이에서 좌우 (+왼쪽 / -오른쪽) | {means['lateral'] * 100:+.0f} cm | "
                  f"{targets['lateral']['p25'] * 100:+.0f} ~ {targets['lateral']['p75'] * 100:+.0f} cm |"]
    lines += [f"| 발사각 (2.6 m 높이 기준) | {means['launch_angle_deg']:.1f}° | "
              f"{_range_text(targets['launch_angle_deg'], '°', 1)} (키에 따라 다름) |",
              f"| 최고점 높이 | {means['apex_height']:.2f} m | {_range_text(targets['apex_height'], ' m', 2)} |", ""]

    if report["consistency"]:
        lines += ["## 일관성 (슛마다 얼마나 같은가)", "",
                  "| | 내 흔들림 (표준편차) | NBA 선수 보통 | 판정 |", "|---|---|---|---|"]
        for row in report["consistency"]:
            digits, unit = row["digits"], row["unit"]
            lines += [f"| {row['label']} | ±{row['std']:.{digits}f}{unit} | ±{row['nba_std']:.{digits}f}{unit} | "
                      f"{row['grade']} ({row['ratio']:.1f}배) |"]
        lines += [""]

    if report["made_vs_missed"]:
        lines += ["## 성공한 슛 vs 실패한 슛 (이번 세션)", "",
                  "같은 사람의 슛끼리 비교: 차이가 큰 항목이 이번 세션에서 결과를 가른 부분입니다.", "",
                  "| | 성공 (중앙값) | 실패 (중앙값) | 중심에서 거리: 성공 / 실패 |", "|---|---|---|---|"]
        for row in report["made_vs_missed"]:
            digits, unit = row["digits"], row["unit"]
            distance = (f"{row['made_abs']:.{digits}f} / {row['missed_abs']:.{digits}f}{unit}"
                        if row["quantity"] in ("depth", "lateral") else "")
            lines += [f"| {row['label']} | {row['made']:+.{digits}f}{unit} | {row['missed']:+.{digits}f}{unit} | "
                      f"{distance} |" if row["quantity"] in ("depth", "lateral") else
                      f"| {row['label']} | {row['made']:.{digits}f}{unit} | {row['missed']:.{digits}f}{unit} | |"]
        lines += [""]

    if report["trend"]:
        lines += ["## 세션 흐름 (초반 / 중반 / 후반)", "",
                  "| 구간 | 슛 | 성공률 | 발사각 | 앞뒤 | 앞뒤 오차 크기 | 좌우 |", "|---|---|---|---|---|---|---|"]
        for row in report["trend"]:
            rate = f"{row['made_rate']:.0%}" if np.isfinite(row["made_rate"]) else "-"
            lateral = f"{row['lateral_cm']:+.0f} cm" if np.isfinite(row["lateral_cm"]) else "-"
            lines += [f"| {row['part']} | {row['shots']} | {rate} | {row['launch_angle_deg']:.1f}° | "
                      f"{row['depth_cm']:+.0f} cm | {row['abs_depth_cm']:.0f} cm | {lateral} |"]
        lines += [""]

    if report["what_if"]:
        lines += ["## 만약 고친다면 (모델)", "",
                  "슛마다 한 가지만 성공한 NBA 자유투의 중앙값으로 바꿔 물리적으로 다시 날려 보고, "
                  "학습된 분류기가 성공 확률을 매깁니다.", "",
                  "| 바꾼 것 | 평균 성공 확률 전 | 후 | 슛 수 |", "|---|---|---|---|"]
        names = {"depth": "앞뒤를 중앙값으로 (힘)", "arc": "진입각을 중앙값으로 (아크)",
                 "lateral": "좌우를 가운데로 (조준)"}
        for name, values in report["what_if"].items():
            lines += [f"| {names[name]} | {values['p_before']:.2f} | {values['p_after']:.2f} | {values['shots']} |"]
        lines += [""]

    lines += ["## 슛별 결과", "", "| 슛 | 결과 | 성공 확률 | 진입각 | 앞뒤 | 좌우 | 피드백 |",
              "|---|---|---|---|---|---|---|"]
    for row in report["shot_table"].itertuples():
        outcome = {1: "성공", 0: "실패"}.get(row.made, "?")
        lateral_text = f"{row.lateral * 100:+.0f} cm" if np.isfinite(row.lateral) else "-"
        p_text = f"{row.p_made:.2f}" if np.isfinite(row.p_made) else "-"
        depth_text = "백보드" if row.backboard else f"{row.depth * 100:+.0f} cm"
        lines += [f"| {row.shot_id} | {outcome} | {p_text} | {row.entry_angle_deg:.1f}° | "
                  f"{depth_text} | {lateral_text} | {row.feedback} |"]
    for name in figure_names:
        lines += ["", f"![{Path(name).stem}]({name})"]
    lines += ["", "---",
              "공의 궤적으로 측정(물리). 기준 범위는 성공한 NBA 자유투 "
              f"{reference['made_shots']}개, 고칠 점 순서는 학습된 분류기의 '만약' 계산. "
              "성공 확률은 림에 닿기 전까지의 궤적으로 잰 도착 위치와 진입각으로 분류기가 계산한 값입니다 "
              "(림 중심에서 40 cm 넘게 벗어나고 백보드도 안 맞으면 0)."]
    return "\n".join(lines) + "\n"

def _display_width(text):
    """Terminal columns of a string (Korean characters take two)."""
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
        return re.sub(r"!\[[^\]]*\]\(([^)]+)\)", r"그림: \1", text)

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
            out.append("※ " + plain(line[2:]))
        elif line.strip() == "---":
            out.append("")
        else:
            out.append(plain(line).rstrip())
    flush()
    return "\n".join(out).strip() + "\n"
