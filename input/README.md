# Input: one shooting session

Put the two whole-session videos here as `side.mp4` and `behind.mp4` (settings: `setting.yaml`).
Videos are git-ignored; only this note and `outcomes.csv` are committed. The files here are
session 1 (34 shots recorded; 32 seen by both cameras, 30 measured, 10 made).

## Recording
- Two phones on tripods, landscape, 30 or 60 fps, fast shutter (bright light) to avoid motion blur.
- **Side camera**: at the side of the lane, the whole flight from the hand to the rim in view.
- **Behind camera** (optional, gives left/right): behind the shooter, slightly to one side so the body
  does not hide the dribble, rim in view.
- **Dribble once or twice before each shot**: the floor bounce synchronizes the two videos
  (the audio is used as a rough guide and as a fallback).
- One shot per clip, or simply keep both cameras recording for the whole session and let
  `run_model.py` cut it (below).
- Start **both** recordings before the first shot (a shot only one camera saw has no left/right).
- Fix the tripods firmly: a slowly sagging or re-placed camera moves the rim in the picture.
  It is tracked (`src/video/rim_tracker.py`), but a still camera is more accurate.
- Portrait or landscape both work (the phone's rotation flag is applied); read the rim position
  from the picture as a player shows it.
- The cameras may have different frame rates (e.g. a 60 fps original and a 30 fps copy sent
  through a messenger app): all times are video timestamps. Prefer the original file, though:
  messenger copies are re-compressed and small balls get blurrier.

## Whole-session videos -> one clip per shot
```
# input/side.mp4, input/behind.mp4, rim position in setting.yaml (rim: side / behind)
python3 run_model.py
```
- A shot is found where the ball is above the rim's pixel row (a free throw is released below
  the rim), with YOLO on every 2nd frame of a band around the rim row.
- The two recordings are aligned by pairing the shots both cameras saw, and by the audio.
- Each clip starts 4 s before the ball passes the rim line (keeps the dribble used for the
  fine sync) and ends 2.5 s after. A shot the behind camera did not see (not recording yet,
  being moved, already stopped) gets a side-only clip `shotNN.mp4`; it is skipped by default (`split: keep_unpaired: true` in setting.yaml keeps it), and the analysis
  leaves out any clip without both views.
- The rim is followed through each recording (template matching, `src/video/rim_tracker.py`): a tripod
  that sags or is moved and set up again shifts the rim in the picture. Give the rim position
  (setting.yaml) as seen in the **middle** of each video; `splits.csv` then holds the rim
  position per clip and the analysis uses it. (session1: the behind camera was moved
  mid-session, 43 px = one ball width; tracking it raised the AUC from 0.80 to 0.92.)
- `splits.csv` lists the cut times, `sync.json` the offset. Check the clips; wrong times can be
  forced with `split: offset_s`, set-up time skipped with `split: start_s` / `end_s` (setting.yaml).

## Files
```
input/
  side.mp4        whole-session video, side camera (required)
  behind.mp4      whole-session video, behind the shooter (optional, gives left/right)
  outcomes.csv    optional: the real result of each shot
result/clips/     made by run_model.py: shot01_side.mp4, shot01_behind.mp4, ..., splits.csv, sync.json
```

`outcomes.csv` (clip names as in result/clips/; without it the outcome seen in the video is used):
```
clip,made
shot01,1
shot02,0
```

## Run
```
python3 run_model.py
```
Settings (input files, rim center in pixels of each camera, split, analysis) are in `setting.yaml`;
the clips, trajectories and the report go to `result/`. With `rim: side: null`, a first run writes
`result/rim_check_<view>.jpg` (frame with a pixel grid) to read the rim center from.
