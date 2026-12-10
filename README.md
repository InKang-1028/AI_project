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
2. **A gradient boosting classifier** trained on real NBA free-throw trajectories predicts make / miss
   from the first fraction of a second of flight.

## Results

| | |
|---|---|
| NBA free throws (100 games, 2015-16 SportVU) | 3,927 (76 % made) |
| AUC at 0.4 s / 0.8 s after release (3-D model, held-out games) | 0.72 / **0.83** |
| AUC of "shooter's FT %" alone | 0.62 - beaten by the trajectory model from **0.32 s** |
| Predicted rim-crossing error at 0.36 s | 9.7 cm (median) |
| YOLO11m pretrained -> fine-tuned, balls in flight found (held-out videos) | 46 % -> **97 %** |
| Video time sync from a dribble bounce (synthetic test) | ~3 ms median error |
| AUC at 0.8 s on video-like input (E8): NBA-trained / video-like-trained model | 0.76 / 0.77 |

Experiments (all in `results/`):

| | Question | Script |
|---|---|---|
| E1 | How precisely is the rim crossing predicted after *t* seconds? | `scripts/run_experiments.py` |
| E2 | Accuracy / AUC vs time after release, against baselines | `scripts/run_experiments.py` |
| E3 | Side camera only (2-D) vs two cameras (3-D) | `scripts/run_experiments.py` |
| E4 | Which features matter | `scripts/run_experiments.py` |
| E5 | Failure cases | `scripts/run_experiments.py` |
| E6 | Pretrained YOLO11 n / s / m on shooting footage | `scripts/eval_yolo_roboflow.py` |
| E6b | Balls in flight vs in the hands; pretrained vs fine-tuned | `scripts/eval_yolo_flight.py` |
| E7 | End-to-end on our own clips | `scripts/validate_video.py` |
| E8 | Classifier on video-like input (noise, 30/60 fps, missed frames) | `scripts/run_e8_video_noise.py` |
| Sync | Dribble-bounce sync with known shifts | `scripts/check_sync_synthetic.py` |

## Quick start

```bash
# Python 3.10-3.12; install PyTorch for your machine first (https://pytorch.org)
pip install -r requirements.txt
```

**Session report on a real NBA player (no video needed - demo):**
```bash
python scripts/download_sportvu.py --num-games 100     # NBA tracking + play-by-play
python scripts/build_ft_dataset.py                      # -> data/processed/ft_*.parquet
python swish.py nba --shooter "Andre Drummond"          # -> results/report/andre_drummond/report.md
```

**Your own shots** (recording guide: [`data/our_shots/README.md`](data/our_shots/README.md)):
```bash
# one long video per camera -> one clip per shot (shot01_side.mp4, shot01_behind.mp4, ...)
python swish.py split data/our_shots/session1 --side side_full.mp4 --behind behind_full.mp4 \
    --rim-side 1530,412 --rim-behind 962,388
python swish.py video data/our_shots/session1 --rim-side 1530,412 --rim-behind 962,388
python predict_video.py --side shot01_side.mp4 --rim-side 1530,412   # one clip, overlay video
python app.py                                                        # Gradio demo
```

**Rebuild the models:**
```bash
python scripts/train_classifier.py              # models/ft_classifier.joblib (~1 min)
python scripts/train_classifier.py --video-like # models/ft_classifier_video.joblib, used for video input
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
frames, calibration and sync errors; `src/video_noise.py`): video-like noise costs about 0.07 AUC, and
training on it gives part of that back (E8).

**Shooting report** (`src/shooting_report.py`):
measure (physics) -> compare with the middle 50 % of *made* NBA free throws (data) -> findings (rules)
-> rank them by a *what-if*: each shot is re-simulated with one thing fixed and the classifier scores
it (model) -> fixed sentences with the numbers. Only rim-relative geometry (entry angle, depth,
left/right) is compared with NBA players; release speed and height depend on body size.

## Repository

```
swish.py               session -> shooting report (split long videos / video / trajectory CSVs / NBA demo)
predict_video.py       one clip -> overlay video, P(made) curve, JSON
app.py                 Gradio demo
src/
  sportvu_loader.py  pbp_loader.py  shot_extractor.py   NBA data -> free-throw trajectories
  trajectory.py  features.py  ft_classifier.py  baselines.py
  ball_detector.py  calibration.py  sync_views.py  merge_views.py  video_pipeline.py
  shot_splitter.py     whole-session videos -> one clip per shot
  rim_tracker.py       rim position per clip (tripod sag / camera moved)
  video_io.py          upright frames from portrait phone videos (rotation flag)
  video_noise.py       video-like copies of NBA shots (E8)
  shooting_report.py   session report
  visualize.py
scripts/               data download, dataset build, training, experiments E1-E8
models/                ft_classifier.joblib (NBA), ft_classifier_video.joblib (video input), shooting_reference.json
results/               experiment tables and figures
data/our_shots/        recording guide (videos are not committed)
```

## Data, weights and licenses

- **NBA SportVU tracking + play-by-play** (2015-16): downloaded by `scripts/download_sportvu.py` from
  the public `sealneaward/nba-movement-data` repository; not redistributed here.
- **Fine-tuning data**: Roboflow "Basketball ball segments from shooting videos" (1,000 frames, one gym,
  one player), split by video for training. Check the dataset's license before redistributing the
  fine-tuned weights; `weights/` is not committed - run `scripts/finetune_yolo.py` or download the release asset.
  Without it, the code falls back to the COCO-pretrained `yolo11m.pt`.
- **Ultralytics YOLO11** is AGPL-3.0.

## Limitations

- The fine-tuning images come from one gym and one player; detection in other places must be checked
  on our own clips (E7).
- The two-camera merge and the dribble sync are verified on synthetic data; real two-camera clips are
  the final check.
- Classifier labels come from NBA players; advice compares rim geometry only, not body-dependent values.
