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
- One shot per clip.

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
