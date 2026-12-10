# Swish or Miss

**Track every free throw from two phone videos, call make or miss from where the ball arrives at the rim, and tell the shooter what to fix.**

EF2039 Programming for AI, Term Project 01.

```
phone videos ──YOLO11 (fine-tuned)──> ball pixels ──calibration──> 3-D trajectory (m)
   side camera: front/back + height       gravity + rim as rulers         │
   behind camera: left/right              sound + dribble time sync       ▼
                                                     parabola through the flight before the rim
                                                                          │
NBA SportVU (3,927 free throws) ──> gradient boosting on the arrival point ──> P(made) per shot
                                                                          │
                                                  shooting report: what to work on first
```

Two AI parts:
1. **YOLO11** turns video into ball coordinates. The COCO-pretrained model misses most balls in
   flight (46 %), so it was fine-tuned on a public basketball dataset: **97 %** of balls in flight found on held-out videos.
2. **A gradient boosting classifier** trained on real NBA free-throw trajectories: P(made) from where
   and how the ball arrives at rim height (`src/model/arrival.py`).

## Results

| | |
|---|---|
| NBA free throws (100 games, 2015-16 SportVU) | 3,927 (76 % made) |
| Arrival point moved by phone-video noise (median) | 3.5 cm |
| Held-out NBA games, video-like input: balanced accuracy, arrival model / physics rule / shooter's FT % | **0.72** / 0.70 / 0.52 |
| Side camera only (2-D) vs two cameras (3-D), AUC on our session | 0.88 vs **0.99** |
| YOLO11m pretrained -> fine-tuned, balls in flight found (held-out videos) | 46 % -> **97 %** |
| Our session (26 shots, 9 made, backboard hits left out): accuracy / AUC | **96 %** / 0.99 |

Backboard hits are reported but not scored: the board cuts the path, so the arrival point says nothing
about make or miss (they stay in the training data).

Experiments (all in `experiments/`):

| | Question | Script |
|---|---|---|
| E1 | How much does phone-video noise move the arrival point? | `scripts/run_experiments.py` |
| E2 | Arrival model vs baselines (always made, shooter's FT %, physics rule) | `scripts/run_experiments.py` |
| E3 | Side camera only (2-D) vs two cameras (3-D) | `scripts/run_experiments.py` |
| E4 | P(made) over the arrival point | `scripts/run_experiments.py` |
| E6 | Pretrained YOLO11 n / s / m on shooting footage | `scripts/eval_yolo_roboflow.py` |
| E6b | Balls in flight vs in the hands; pretrained vs fine-tuned | `scripts/eval_yolo_flight.py` |
| E7 | End-to-end on our own session | `run_model.py` |

## Quick start

**1. Get the code and the environment**
```bash
git clone https://github.com/InKang-1028/AI_project.git
cd AI_project
conda create -n swish python=3.12 -y
conda activate swish
# PyTorch for your machine first (CUDA or CPU): https://pytorch.org/get-started/locally/
pip install torch
pip install -r requirements.txt
```
The fine-tuned ball detector (`weights/ball_yolo11m_ft.pt`, 39 MB), the classifier
(`models/arrival_classifier.joblib`) and the NBA reference (`models/shooting_reference.json`) are in the
repository: nothing else has to be downloaded to run the program.

**2. Run the demo (in the repository)**

`input/demo/` holds 5 shots of our session (3 made, 2 missed; 38 s, 39 MB): the program's own shot
clips of shot21, 22, 23, 26 and 27, joined without re-encoding, with their outcomes in `outcomes.csv`.
Point the input to it in `setting.yaml` and run:
```yaml
input:
  folder: input/demo
```
```bash
python3 run_model.py
```

**3. Run on a full session / your own videos**
```bash
# put the videos in input/: side.mp4 (side camera), behind.mp4 (behind the shooter, optional)
# setting.yaml: input: folder: input
python3 run_model.py
```
Every setting is in `setting.yaml` (input files, rim position, split, analysis, output folder).
Output in `result/` (our full session is committed there as the expected result: `report.txt`,
figures, `shots.csv`, `trajectories/`). For a new camera set-up, set `rim: side: null`
(and `behind: null`), run once, read the rim center from `result/rim_check_*.jpg` and put it into
`setting.yaml`.

`outcomes.csv` (optional, next to the videos) holds the real result of each shot, clip names as
`run_model.py` makes them (`clip,made` with made = 1 / 0); without it the outcome seen in the video is used.

**Recording guide**
- Two phones on tripods, fast shutter (bright light) against motion blur; 30 or 60 fps, portrait or landscape.
- **Side camera**: beside the lane, the whole flight from the hand to the rim in view.
- **Behind camera** (optional, gives left/right): behind the shooter, slightly to one side, rim in view.
- Start both recordings before the first shot and keep them running; `run_model.py` cuts the shots.
- **Dribble once or twice before each shot**: the floor bounce synchronizes the two videos.
- Fix the tripods firmly: a sagging camera moves the rim in the picture (tracked, but a still camera
  is more accurate). Give the rim position as seen in the middle of each video.

**Hardware and run time**

| One NVIDIA A100 GPU, 6 CPU cores | Our session (34 shots, 7 min of video) |
|---|---|
| Run time | about 20 min |

Most of the time is video decoding, YOLO and re-encoding the clips (ffmpeg on the CPU). Ball detections
are cached in `.cache/detections`, so changing the analysis settings and running again is faster.

A CUDA GPU is recommended (YOLO11m at 1280 px); a CPU works but is many times slower.
Disk: about 2 GB for a full session (videos + clips). Tested on Ubuntu with Python 3.12.

**Rebuild the data, models and experiments:**
```bash
python scripts/download_sportvu.py --num-games 100     # NBA tracking + play-by-play
python scripts/build_ft_dataset.py                      # -> data/processed/ft_*.parquet
python scripts/run_experiments.py                       # E1-E4 -> experiments/ (~30 s)
python scripts/train_arrival_model.py           # models/arrival_classifier.joblib, used by run_model.py
python scripts/build_shooting_reference.py    # models/shooting_reference.json
python scripts/finetune_yolo.py --epochs 80   # weights/ball_yolo11m_ft.pt (~25 min on one GPU)
```

## How it works

**From video to meters.** YOLO11 finds the ball in each frame; frames are linked into one track.
The side camera is calibrated with *gravity as a ruler*: during free flight the ball falls with
9.81 m/s², so the pixel acceleration gives meters per pixel (the ball size is an independent check).
The behind camera measures left/right using the ball's own width as the scale.
The two videos are synchronized by their **sound** (one offset for the whole session), refined on a
**dribble bounce** before each shot: the moment the ball hits the floor is found to a few milliseconds
in both views (a physics fit through the falling and rising frames). Left/right is taken frame by
frame at the same instant, so frames after the ball touches the rim never leak into the measurement.

**From trajectory to arrival.** Release is when the ball rises through 2.6 m. Only the flight before the
ball can touch the rim (more than 35 cm from the rim center) is used: a parabola with known gravity is
fitted (linear least squares per axis), giving release speed, launch angle, apex, the entry angle and
the arrival point where the ball falls through rim height. NBA tracking data and our videos share one
trajectory format, so the model does not know where a shot came from.

**P(made) from the arrival.** The shot is judged by where and how the ball arrives at rim height: distance from the rim center,
front/back depth and entry angle (`src/model/arrival.py`). Release values are left out: they depend on
the shooter's body and style (a 63 degree launch is beyond every NBA free throw). Trained on video-like copies of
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
  model/    arrival classifier, ballistic fit, baselines, video-like noise, E1-E4 plots
  video/    ball detector (YOLO11), shot splitter, camera sync, rim tracking, calibration,
            clip -> 3-D trajectory (clip_analysis), folder of clips -> trajectories (session)
  report/   measure -> NBA reference -> what-if -> diagnose -> text report + figures
scripts/               data download, dataset build, training, experiments (E1-E4, E6), presentation figures
models/                arrival_classifier.joblib, shooting_reference.json
input/                 side.mp4, behind.mp4 (full session, not committed), outcomes.csv, recording guide,
                       demo/ (5 shots of the session: side.mp4, behind.mp4, outcomes.csv)
result/                run_model.py output only (session1: report.txt, figures, shots.csv, clips/, trajectories/)
experiments/           experiment tables and figures (E1-E4, E6, YOLO fine-tuning curves)
data/                  training data, downloaded by scripts (NBA SportVU, Roboflow; not committed)
```

## Data, weights and licenses

Everything below is open data or open-source; nothing is redistributed except our own videos and weights.

| Data / model | Where from | How we got it | Used for |
|---|---|---|---|
| NBA SportVU ball tracking, 2015-16 season (100 games, 25 fps, 3-D ball position) | GitHub [`sealneaward/nba-movement-data`](https://github.com/sealneaward/nba-movement-data) (`data/*.7z`), a mirror of the public SportVU release | `python scripts/download_sportvu.py --num-games 100`: downloads each game's `.7z`, keeps only the ball track (Parquet in `data/processed/ball_tracks/`) | training and evaluating the arrival classifier (E1-E4), NBA reference ranges |
| NBA play-by-play (stats.nba.com format) of the same games | same repository (`data/events/<game_id>.csv`) | downloaded by the same script | free-throw events and made / missed labels |
| Roboflow "Basketball Ball Segments From Shooting Videos" v1 (1,000 images, class `Ball-Basketball`) | Roboflow Universe | exported on 2026-12-07 in "YOLOv8" format with a free Roboflow account, unzipped to `data/roboflow/` | fine-tuning YOLO11m (`scripts/finetune_yolo.py`, re-split by video) and E6 |
| YOLO11m COCO-pretrained weights (`yolo11m.pt`) | [Ultralytics](https://github.com/ultralytics/ultralytics) | downloaded automatically by Ultralytics on first use | starting point of the fine-tuning |
| Our session videos (side + behind phone, 34 shots) | recorded by us | - | testing the whole program (`result/`) |

Licenses: Ultralytics YOLO11 is AGPL-3.0. The NBA tracking data is used for research / education only
and is not redistributed here (the scripts download it). Check the Roboflow dataset's license on its
page before redistributing the fine-tuned weights `weights/ball_yolo11m_ft.pt` (committed;
`scripts/finetune_yolo.py` rebuilds them).

## Limitations

- Free throws only; the rim position is set once per camera set-up (`setting.yaml`).
- Ball spin is not measured.
- One recorded session (30 shots, 10 made) so far.
- The fine-tuning images come from one gym and one player; detection elsewhere should be checked
  on the new clips (`result/rim_check_*.jpg`, detection rate in the run log).
