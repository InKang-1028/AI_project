"""
Swish or Miss - full run: two whole-session videos -> shooting report.

    python3 run_model.py                      # settings from setting.yaml
    python3 run_model.py --settings my.yaml

Steps (settings in setting.yaml):
    1. rim     check the rim position of each camera (result/rim_check_<view>.jpg)
    2. split   find every shot in input/side.mp4 (+ input/behind.mp4), sync the two
               cameras, cut one clip per shot (result/clips/)
    3. analyse ball detection -> 3-D trajectory of each shot -> P(made) from the flight before the rim
    4. report  measurements vs made NBA free throws, what to fix first, consistency,
               session flow, per-shot feedback (result/report.txt + figures)

Output (result/):
    report.txt            shooting report
    report.json           every number of the report
    shots.csv             one row per shot
    rim_top_view.png, arcs_side_view.png, session_flow.png
    rim_check_side.jpg, rim_check_behind.jpg   the rim position used
    clips/                shotNN_side.mp4, shotNN_behind.mp4, splits.csv, sync.json
    trajectories/         one CSV per shot (t, along, lateral, height)
    run_log.txt           settings and the time of each step
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.common.seeding import set_seed, use_all_cores  # noqa: E402

DEFAULT_SETTINGS = REPO_ROOT / "setting.yaml"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def load_settings(path):
    with open(path, encoding="utf-8") as file:
        settings = yaml.safe_load(file)

    def resolve(value):
        return None if value in (None, "") else (REPO_ROOT / value if not Path(value).is_absolute() else Path(value))

    folder = resolve(settings["input"]["folder"])
    settings["side_video"] = folder / settings["input"]["side"]
    behind = settings["input"].get("behind")
    settings["behind_video"] = folder / behind if behind and (folder / behind).exists() else None
    outcomes = settings["input"].get("outcomes")
    settings["outcomes_file"] = folder / outcomes if outcomes else None      # next to the videos
    settings["output_dir"] = resolve(settings["output"]["folder"])
    settings["analysis"]["classifier"] = resolve(settings["analysis"]["classifier"])
    settings["analysis"]["ball_detector"] = resolve(settings["analysis"]["ball_detector"])
    return settings


def check_inputs(settings):
    problems = []
    if not settings["side_video"].exists():
        problems.append(f"side video not found: {settings['side_video']}")
    for key in ("classifier", "ball_detector"):
        if not settings["analysis"][key].exists():
            problems.append(f"{key} not found: {settings['analysis'][key]}")
    if settings["outcomes_file"] is not None and not settings["outcomes_file"].exists():
        problems.append(f"outcomes file not found: {settings['outcomes_file']}")
    if problems:
        sys.exit("Cannot run:\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# 1. Rim position check
# ---------------------------------------------------------------------------
def middle_frame(video_path):
    from src.common.video_io import open_video

    capture = open_video(video_path)
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) / 2))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        sys.exit(f"Cannot read {video_path}")
    return frame


def rim_check_image(video_path, rim, output_path):
    """Middle frame with a 100 px grid (to read a position from) and the rim used, if any."""
    frame = middle_frame(video_path)
    height, width = frame.shape[:2]
    for x in range(0, width, 100):
        cv2.line(frame, (x, 0), (x, height), (255, 255, 255) if x % 500 else (0, 255, 255), 1)
        cv2.putText(frame, str(x), (x + 3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for y in range(0, height, 100):
        cv2.line(frame, (0, y), (width, y), (255, 255, 255) if y % 500 else (0, 255, 255), 1)
        cv2.putText(frame, str(y), (3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if rim is not None:
        center = (int(rim[0]), int(rim[1]))
        cv2.circle(frame, center, 40, (0, 0, 255), 3)
        cv2.drawMarker(frame, center, (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
        zoom = frame[max(0, center[1] - 120):center[1] + 120, max(0, center[0] - 160):center[0] + 160]
        zoom = cv2.resize(zoom, None, fx=2, fy=2)
        frame[height - zoom.shape[0]:, width - zoom.shape[1]:] = zoom      # enlarged view, bottom right
    cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])


def rim_positions(settings, log):
    rims = {}
    views = [("side", settings["side_video"])]
    if settings["behind_video"] is not None:
        views.append(("behind", settings["behind_video"]))
    missing = []
    for view, video in views:
        value = (settings.get("rim") or {}).get(view)
        rim = (float(value[0]), float(value[1])) if value is not None else None
        path = settings["output_dir"] / f"rim_check_{view}.jpg"
        rim_check_image(video, rim, path)
        if rim is None:
            missing.append(f"rim.{view}: open {path.relative_to(REPO_ROOT)} and read the rim center (x, y)")
        else:
            log(f"  {view} rim: {rim[0]:.0f},{rim[1]:.0f} (check: {path.name})")
        rims[view] = rim
    if missing:
        sys.exit("Set the rim position in setting.yaml, then run again:\n  " + "\n  ".join(missing))
    return rims


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS, help="settings file (default setting.yaml)")
    args = parser.parse_args()

    settings = load_settings(args.settings)
    check_inputs(settings)
    set_seed()
    cores = use_all_cores()

    from src.video.ball_detector import DEFAULT_CACHE_DIR, BallDetector
    from src.model.arrival import ArrivalClassifier
    from src.report import to_shot, write_report
    from src.video.session import trajectories_from_videos
    from src.video.shot_splitter import split_session

    output_dir = settings["output_dir"]
    clips_dir = output_dir / "clips"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(text=""):
        print(text)
        log_lines.append(text)

    times = {}
    start = time.time()
    log(f"Swish or Miss - {time.strftime('%Y-%m-%d %H:%M:%S')}  (CPU cores: {cores})")
    log(f"  side  : {settings['side_video']}")
    log(f"  behind: {settings['behind_video'] or '- (side camera only: left/right not measured)'}")

    log("1/4 rim position")
    rims = rim_positions(settings, log)

    analysis = settings["analysis"]
    detector = BallDetector(str(analysis["ball_detector"]),
                            cache_dir=DEFAULT_CACHE_DIR if analysis.get("use_cache", True) else None)

    log("2/4 split the session into clips")
    step = time.time()
    if clips_dir.exists():
        shutil.rmtree(clips_dir)                    # clips of an earlier run must not mix in
    split = settings["split"]
    table = split_session(settings["side_video"], clips_dir, rims["side"], settings["behind_video"], rims.get("behind"),
                          detector=detector, offset_s=split.get("offset_s"), start_s=split.get("start_s") or 0.0,
                          end_s=split.get("end_s"), paired_only=not split.get("keep_unpaired", False), log=log)
    if settings["outcomes_file"] is not None:
        shutil.copy(settings["outcomes_file"], clips_dir / "outcomes.csv")
    times["split"] = time.time() - step
    log(f"  {len(table)} clips ({times['split']:.0f} s)")

    log("3/4 analyse the clips (ball -> 3-D trajectory -> P(made))")
    step = time.time()
    trajectories = trajectories_from_videos(clips_dir, rims["side"], rims.get("behind"), output_dir / "trajectories",
                                            side_band=analysis.get("side_band", True),
                                            frame_step_side=analysis.get("frame_step_side", 1),
                                            keep_unpaired=split.get("keep_unpaired", False), detector=detector)
    classifier = ArrivalClassifier.load(analysis["classifier"])
    shots = [shot for shot in (to_shot(trajectory, classifier) for trajectory in trajectories) if shot is not None]
    times["analyse"] = time.time() - step
    log(f"  {len(shots)} of {len(trajectories)} shots measured ({times['analyse']:.0f} s)")
    if not shots:
        sys.exit("No usable shot: check result/rim_check_*.jpg and the videos.")

    log("4/4 shooting report")
    step = time.time()
    write_report(shots, classifier, output_dir)
    times["report"] = time.time() - step
    if not settings["output"].get("keep_clips", True):
        for video in clips_dir.glob("*.mp4"):
            video.unlink()

    total = time.time() - start
    log()
    log(f"Done in {total:.0f} s (split {times['split']:.0f} s, analysis {times['analyse']:.0f} s, "
        f"report {times['report']:.0f} s) -> {output_dir}")
    (output_dir / "run_log.txt").write_text("\n".join(log_lines) + "\n\nsettings:\n"
                                            + Path(args.settings).read_text(encoding="utf-8"), encoding="utf-8")
    print()
    print((output_dir / "report.txt").read_text(encoding="utf-8"))



if __name__ == "__main__":
    main()
