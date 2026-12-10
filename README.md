# Swish or Miss

**Predict whether a free throw goes in while the ball is still in the air - and tell the shooter what to fix.**

EF2039 Programming for AI, Term Project 01.

```
phone video(s) ──YOLO11 (fine-tuned)──> ball pixels ──calibration──> 3-D trajectory (m)
   side camera: front/back + height          gravity as a ruler            │
   behind camera: left/right                 dribble-bounce time sync       │
                                                                            ▼
NBA SportVU tracking (3,927 free throws) ──physics features──> gradient boosting ──> P(made) every 0.04 s
                                                                            │
                                                     session report: what to work on first
```

Two AI parts:
1. **YOLO11** turns video into ball coordinates. The COCO-pretrained model misses most balls in
   flight (46 %), so it was fine-tuned on a public basketball dataset: **97 %** of balls in flight found on held-out videos.
2. **Gradient boosting classifiers** trained on real NBA free-throw trajectories: for the video
   analysis, P(made) from where and how the ball arrives at rim height (`src/model/arrival.py`);
   for the NBA experiments E1-E5, make / miss from the first fraction of a second of flight.

## Results

| | |
|---|---|
| NBA free throws (100 games, 2015-16 SportVU) | 3,927 (76 % made) |
| AUC at 0.4 s / 0.8 s after release (3-D model, held-out games) | 0.72 / **0.83** |
| AUC of "shooter's FT %" alone | 0.62 - beaten by the trajectory model from **0.32 s** |
| Predicted rim-crossing error at 0.36 s | 9.7 cm (median) |
| YOLO11m pretrained -> fine-tuned, balls in flight found (held-out videos) | 46 % -> **97 %** |
| Our session (30 shots, 10 made): AUC of P(made) at 0.4 s, video model | 0.91 |

Experiments (all in `experiments/`):

| | Question | Script |
|---|---|---|
| E1 | How precisely is the rim crossing predicted after *t* seconds? | `scripts/run_experiments.py` |
| E2 | Accuracy / AUC vs time after release, against baselines | `scripts/run_experiments.py` |
| E3 | Side camera only (2-D) vs two cameras (3-D) | `scripts/run_experiments.py` |
| E4 | Which features matter | `scripts/run_experiments.py` |
| E5 | Failure cases | `scripts/run_experiments.py` |
| E6 | Pretrained YOLO11 n / s / m on shooting footage | `scripts/eval_yolo_roboflow.py` |
| E6b | Balls in flight vs in the hands; pretrained vs fine-tuned | `scripts/eval_yolo_flight.py` |
| E7 | End-to-end on our own session | `run_model.py` |

## Quick start

```bash
# Python 3.10-3.12; install PyTorch for your machine first (https://pytorch.org)
pip install -r requirements.txt
```

**Full run on your own session (two whole-session videos -> shooting report):**
```bash
# put the videos in input/: side.mp4 (side camera), behind.mp4 (behind the shooter, optional)
python3 run_model.py
```
Every setting is in `setting.yaml` (input files, rim position, split, analysis, output folder).
Output in `result/`: `report.txt` (shooting report, Korean), figures, `shots.csv`, the clips of each shot
and `rim_check_<view>.jpg` (the rim position used, on a pixel grid). For a new camera set-up, set
`rim: side: null` (and `behind: null`), run once, read the rim center from `result/rim_check_*.jpg`
and put it into `setting.yaml`. Needs the fine-tuned ball detector `weights/ball_yolo11m_ft.pt`
(`scripts/finetune_yolo.py`) and the classifier `models/arrival_classifier.joblib`.

Recording guide: [`input/README.md`](input/README.md).

**Rebuild the data, models and experiments:**
```bash
python scripts/download_sportvu.py --num-games 100     # NBA tracking + play-by-play
python scripts/build_ft_dataset.py                      # -> data/processed/ft_*.parquet
python scripts/run_experiments.py                       # E1-E5 -> experiments/
python scripts/train_classifier.py              # models/ft_classifier.joblib (~1 min)
python scripts/train_classifier.py --video-like # models/ft_classifier_video.joblib (experiments)
python scripts/train_arrival_model.py           # models/arrival_classifier.joblib, used by run_model.py
python scripts/build_shooting_reference.py    # models/shooting_reference.json
python scripts/finetune_yolo.py --epochs 80   # weights/ball_yolo11m_ft.pt (~25 min on one GPU)
```

## How it works

**From video to meters.** YOLO11 finds the ball in each frame; frames are linked into one track.
The side camera is calibrated with *gravity as a ruler*: during free flight the ball falls with
9.81 m/s², so the pixel acceleration gives meters per pixel (the ball size is an independent check).
The behind camera measures left/right using the ball's own width as the scale.
The two videos are synchronized on a **dribble bounce** before the shot: the moment the ball hits the
floor is found to a few milliseconds in both views (a physics fit through the falling and rising frames).

**From trajectory to prediction.** Release is when the ball rises through 2.6 m. From the frames seen
so far, a parabola with known gravity is fitted (linear least squares per axis), giving release speed,
launch angle, apex, the predicted point where the ball falls through rim height, the entry angle, and the
fit error. A HistGradientBoosting classifier (balanced classes, shallow trees, early stopping) maps these
to P(made); one model covers every observation time (`obs_time` is a feature). NBA tracking data and our
videos share one trajectory format, so the model does not know where a shot came from.
For video input a second model is trained on *video-like* copies of the NBA shots (30/60 fps, missed
frames, calibration and sync errors; `src/model/video_noise.py`): video-like noise costs about 0.07 AUC, and
training on it gives part of that back.

**Video analysis: P(made) from the arrival.** `run_model.py` sees the whole flight before the rim, so
the shot is judged by where and how the ball arrives at rim height: distance from the rim center,
front/back depth and entry angle (`src/model/arrival.py`). Release values are left out: they depend on
the shooter's body and style (a 63 degree launch, beyond every NBA free throw, confused the
early-flight model although the ball arrived in the middle of the rim). Trained on video-like copies of
the NBA shots, measured exactly like our videos; P(made) falls with the distance (monotonic
constraint), and a ball arriving more than 40 cm from the rim center (35 cm rim contact + 5 cm
measurement margin) without the backboard is a sure miss.

**Shooting report** (`src/report/`):
measure (physics) -> compare with the middle 50 % of *made* NBA free throws (data) -> findings (rules)
-> rank them by a *what-if*: each shot is re-simulated with one thing fixed and the arrival classifier
scores it (model) -> fixed sentences with the numbers. Only rim-relative geometry (entry angle, depth,
left/right) is compared with NBA players; release speed and height depend on body size.

## Repository

```
run_model.py           two session videos -> shooting report (settings: setting.yaml, output: result/)
src/
  common/   constants, trajectory format, seeding, video reading, figure colors
  nba/      SportVU + play-by-play -> free-throw trajectories (training data)
  model/    arrival classifier (video), early-flight classifier + features + baselines (experiments), video-like noise, E1-E5 plots
  video/    ball detector (YOLO11), shot splitter, camera sync, rim tracking, calibration,
            clip -> 3-D trajectory (clip_analysis), folder of clips -> trajectories (session)
  report/   measure -> NBA reference -> what-if -> diagnose -> Korean text + figures
scripts/               data download, dataset build, training, experiments E1-E6, presentation figures
models/                arrival_classifier.joblib (video analysis), ft_classifier*.joblib (experiments), shooting_reference.json
input/                 side.mp4, behind.mp4 (session videos, not committed), outcomes.csv, recording guide
result/                run_model.py output only (session1: report.txt, figures, shots.csv, clips/, trajectories/)
experiments/           experiment tables and figures (E1-E6, YOLO fine-tuning curves)
data/                  training data, downloaded by scripts (NBA SportVU, Roboflow; not committed)
```

## Data, weights and licenses

- **NBA SportVU tracking + play-by-play** (2015-16): downloaded by `scripts/download_sportvu.py` from
  the public `sealneaward/nba-movement-data` repository; not redistributed here.
- **Fine-tuning data**: Roboflow "Basketball ball segments from shooting videos" (1,000 frames, one gym,
  one player), split by video for training. Check the dataset's license before redistributing the
  fine-tuned weights; `weights/ball_yolo11m_ft.pt` is committed (`scripts/finetune_yolo.py` rebuilds it).
  Without it, the code falls back to the COCO-pretrained `yolo11m.pt`.
- **Ultralytics YOLO11** is AGPL-3.0.

## Limitations

- The fine-tuning images come from one gym and one player; detection in other places must be checked
  on our own clips (E7).
- The two-camera merge and the dribble sync are verified on synthetic data; real two-camera clips are
  the final check.
- Classifier labels come from NBA players; advice compares rim geometry only, not body-dependent values.
