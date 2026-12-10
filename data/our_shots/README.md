# Our own free-throw clips

Put the clips of one session in a folder, e.g. `data/our_shots/session1/`.
Videos are git-ignored; only this note and the CSV files are committed.

## Recording
- Two phones on tripods, landscape, 30 or 60 fps, fast shutter (bright light) to avoid motion blur.
- **Side camera**: at the side of the lane, the whole flight from the hand to the rim in view.
- **Behind camera** (optional, gives left/right): behind the shooter, slightly to one side so the body
  does not hide the dribble, rim in view.
- **Dribble once or twice before each shot**: the floor bounce synchronizes the two videos
  (the audio is used as a rough guide and as a fallback).
- One shot per clip, or simply keep both cameras recording for the whole session and let
  `swish.py split` cut it (below).
- Start **both** recordings before the first shot (a shot only one camera saw has no left/right).
- Fix the tripods firmly: a slowly sagging or re-placed camera moves the rim in the picture.
  It is tracked (`src/rim_tracker.py`), but a still camera is more accurate.
- Portrait or landscape both work (the phone's rotation flag is applied); read the rim position
  from the picture as a player shows it.
- The cameras may have different frame rates (e.g. a 60 fps original and a 30 fps copy sent
  through a messenger app): all times are video timestamps. Prefer the original file, though:
  messenger copies are re-compressed and small balls get blurrier.

## Whole-session videos -> one clip per shot
```
python swish.py split data/our_shots/session1 --side IMG_side.mp4 --behind IMG_behind.mp4 \
    --rim-side 765,897 --rim-behind 515,835
```
- A shot is found where the ball is above the rim's pixel row (a free throw is released below
  the rim), with YOLO on every 2nd frame of a band around the rim row.
- The two recordings are aligned by pairing the shots both cameras saw, and by the audio.
- Each clip starts 4 s before the ball passes the rim line (keeps the dribble used for the
  fine sync) and ends 2.5 s after. A shot the behind camera did not see (not recording yet,
  being moved, already stopped) gets a side-only clip `shotNN.mp4`; `--paired-only` skips it.
- The rim is followed through each recording (template matching, `src/rim_tracker.py`): a tripod
  that sags or is moved and set up again shifts the rim in the picture. Give `--rim-side` /
  `--rim-behind` as seen in the **middle** of each video; `splits.csv` then holds the rim
  position per clip and `swish.py video` uses it. (session1: the behind camera was moved
  mid-session, 43 px = one ball width; tracking it raised the AUC from 0.80 to 0.92.)
- `splits.csv` lists the cut times, `sync.json` the offset. Check the clips; wrong times can be
  forced with `--shot-times 12.3,40.1,...` and `--offset`, set-up time skipped with `--start`.

## File names
```
session1/
  shot01_side.mp4      shot01_behind.mp4
  shot02_side.mp4      shot02_behind.mp4
  shot03.mp4           <- side camera only
  outcomes.csv         <- optional: the real results
```

`outcomes.csv` (otherwise the outcome seen in the video is used):
```
clip,made
shot01,1
shot02,0
```

## Run
```
python swish.py video data/our_shots/session1 --rim-side 1530,412 --rim-behind 962,388
```
`--rim-side` / `--rim-behind` are the rim center in pixels in each camera (the same for the
whole session when the tripods do not move; read them from any frame, e.g. with an image viewer).
