# Shooting report

**34 shots analysed** (22 / 34 made). Side + behind camera (left/right measured).

## What to work on (most important first)

1. **Too short** - fixing this alone: P(made) +30 %p (model what-if)  
   Typically (median) 8 cm short (front / back; made NBA free throws: -8 to +5 cm). 38% of your shots were clearly short, 3% clearly long (NBA shots overall: 31% outside the made range). Tip: add a little power (legs), keep the same arc.
2. **Scattered left / right** - fixing this alone: P(made) +14 %p (model what-if)  
   The typical shot is fine (-1 cm), but 21% of your shots were clearly left, 21% clearly right (NBA shots overall: 25% outside the made range). Tip: the typical shot is fine, the shots are not repeatable - slow, identical routine.

## Your typical shot vs. made NBA free throws

| | You (median) | Made NBA free throws (middle 50 %) |
|---|---|---|
| Entry angle | 48.4 deg | 43.6-48.1 deg |
| Depth at rim height (+ short / - long) | +8 cm | -8 to +5 cm |
| Left (+) / right (-) at rim height | -1 cm | -4 to +5 cm |
| Launch angle (at 2.6 m height) | 53.4 deg | 49.7-53.3 deg (depends on your height) |
| Apex height | 4.13 m | 3.91-4.10 m |

## What if (model)

Each shot is re-simulated with one thing changed to the made-NBA median, and the trained classifier scores it.

| Change | Mean P(made) before | after | Shots |
|---|---|---|---|
| Depth to the made median (power) | 0.47 | 0.76 | 34 |
| Entry angle to the made median (arc) | 0.47 | 0.47 | 34 |
| Left/right to the center (aim) | 0.47 | 0.60 | 34 |

## Shots

| Shot | Outcome | P(made) live | Entry angle | Depth | Left/right |
|---|---|---|---|---|---|
| 0021500002_160 | missed | 0.20 | 48.1 deg | +38 cm | -7 cm |
| 0021500002_163 | missed | 0.18 | 49.6 deg | +18 cm | -6 cm |
| 0021500011_80 | made | 0.63 | 50.6 deg | +6 cm | -14 cm |
| 0021500011_83 | missed | 0.28 | 52.4 deg | +18 cm | -8 cm |
| 0021500011_405 | missed | 0.18 | 49.7 deg | +13 cm | -13 cm |
| 0021500011_407 | missed | 0.35 | 51.2 deg | +11 cm | -11 cm |
| 0021500011_413 | made | 0.57 | 47.2 deg | -7 cm | +5 cm |
| 0021500011_415 | made | 0.59 | 47.5 deg | +3 cm | -11 cm |
| 0021500011_420 | made | 0.45 | 49.8 deg | +8 cm | +5 cm |
| 0021500011_425 | missed | 0.15 | 48.1 deg | +9 cm | -2 cm |
| 0021500021_63 | made | 0.48 | 46.5 deg | -1 cm | -2 cm |
| 0021500021_65 | missed | 0.25 | 46.9 deg | +10 cm | -20 cm |
| 0021500021_474 | missed | 0.23 | 42.0 deg | +20 cm | +19 cm |
| 0021500021_476 | made | 0.48 | 49.7 deg | +5 cm | +9 cm |
| 0021500046_12 | made | 0.72 | 46.4 deg | -1 cm | -7 cm |
| 0021500046_181 | made | 0.80 | 48.3 deg | +0 cm | +3 cm |
| 0021500046_183 | made | 0.62 | 48.7 deg | -14 cm | -3 cm |
| 0021500046_277 | made | 0.72 | 49.0 deg | +12 cm | -2 cm |
| 0021500063_474 | made | 0.56 | 46.0 deg | +14 cm | +10 cm |
| 0021500063_476 | made | 0.48 | 48.4 deg | +18 cm | +12 cm |
| 0021500078_192 | missed | 0.53 | 48.0 deg | +14 cm | -12 cm |
| 0021500078_301 | made | 0.54 | 46.2 deg | +9 cm | +12 cm |
| 0021500078_353 | missed | 0.66 | 47.2 deg | +26 cm | +3 cm |
| 0021500078_437 | made | 0.55 | 48.4 deg | +3 cm | +11 cm |
| 0021500094_39 | missed | 0.15 | 49.6 deg | +23 cm | -1 cm |
| 0021500094_41 | missed | 0.39 | 50.1 deg | +23 cm | -1 cm |
| 0021500094_233 | made | 0.81 | 48.7 deg | -1 cm | +6 cm |
| 0021500094_236 | made | 0.42 | 48.6 deg | -0 cm | +15 cm |
| 0021500094_477 | made | 0.84 | 46.6 deg | +6 cm | -3 cm |
| 0021500094_480 | made | 0.64 | 49.3 deg | +1 cm | -15 cm |
| 0021500094_506 | made | 0.44 | 51.0 deg | +16 cm | +0 cm |
| 0021500094_508 | made | 0.66 | 45.4 deg | -3 cm | +12 cm |
| 0021500094_547 | made | 0.37 | 46.5 deg | +7 cm | +10 cm |
| 0021500094_553 | made | 0.78 | 47.4 deg | -1 cm | +1 cm |

![rim_top_view](rim_top_view.png)

![arcs_side_view](arcs_side_view.png)

---
Measured from the ball trajectory (physics); ranges from 2906 made NBA free throws; ranking by the trained classifier's what-if.
