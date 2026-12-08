# Shooting report

**39 shots analysed** (38 / 39 made). Side + behind camera (left/right measured).

You made 97% of your shots - above a typical NBA free-throw percentage (77%). The points below are fine-tuning.

## What to work on (most important first)

1. **Scattered left / right** - fixing this alone: P(made) +8 %p (model what-if)  
   The typical shot is fine (-0 cm), but 13% of your shots were clearly left, 18% clearly right (NBA shots overall: 25% outside the made range). Tip: the typical shot is fine, the shots are not repeatable - slow, identical routine.

## Your typical shot vs. made NBA free throws

| | You (median) | Made NBA free throws (middle 50 %) |
|---|---|---|
| Entry angle | 48.4 deg | 43.6-48.1 deg |
| Depth at rim height (+ short / - long) | +0 cm | -8 to +5 cm |
| Left (+) / right (-) at rim height | -0 cm | -4 to +5 cm |
| Launch angle (at 2.6 m height) | 53.7 deg | 49.7-53.3 deg (depends on your height) |
| Apex height | 4.04 m | 3.91-4.10 m |

## What if (model)

Each shot is re-simulated with one thing changed to the made-NBA median, and the trained classifier scores it.

| Change | Mean P(made) before | after | Shots |
|---|---|---|---|
| Depth to the made median (power) | 0.76 | 0.90 | 39 |
| Entry angle to the made median (arc) | 0.76 | 0.70 | 39 |
| Left/right to the center (aim) | 0.76 | 0.85 | 39 |

## Shots

| Shot | Outcome | P(made) live | Entry angle | Depth | Left/right |
|---|---|---|---|---|---|
| 0021500003_61 | made | 0.84 | 50.3 deg | -5 cm | +11 cm |
| 0021500003_63 | made | 0.70 | 47.6 deg | +13 cm | +16 cm |
| 0021500003_225 | made | 0.75 | 46.5 deg | -2 cm | +1 cm |
| 0021500003_291 | made | 0.43 | 48.1 deg | +7 cm | -9 cm |
| 0021500003_293 | made | 0.93 | 46.6 deg | +5 cm | -15 cm |
| 0021500003_323 | made | 0.46 | 51.3 deg | +19 cm | -15 cm |
| 0021500003_325 | made | 0.34 | 46.7 deg | +10 cm | -10 cm |
| 0021500035_82 | made | 0.93 | 51.5 deg | +11 cm | -3 cm |
| 0021500035_84 | made | 0.91 | 47.9 deg | -1 cm | -2 cm |
| 0021500035_247 | made | 0.61 | 50.8 deg | +0 cm | +0 cm |
| 0021500035_249 | made | 0.89 | 51.2 deg | +9 cm | +1 cm |
| 0021500035_252 | made | 0.95 | 49.2 deg | -6 cm | -0 cm |
| 0021500035_355 | made | 0.58 | 49.4 deg | -8 cm | -12 cm |
| 0021500035_358 | made | 0.31 | 47.8 deg | -8 cm | -6 cm |
| 0021500035_423 | made | 0.64 | 51.0 deg | -5 cm | -6 cm |
| 0021500035_542 | made | 0.87 | 48.6 deg | +1 cm | +4 cm |
| 0021500035_560 | made | 0.37 | 48.7 deg | -6 cm | -6 cm |
| 0021500035_562 | made | 0.73 | 48.1 deg | -10 cm | -4 cm |
| 0021500051_19 | made | 0.87 | 47.1 deg | -0 cm | +3 cm |
| 0021500051_238 | made | 0.91 | 48.1 deg | +0 cm | +6 cm |
| 0021500051_329 | made | 0.18 | 50.7 deg | +29 cm | -11 cm |
| 0021500051_351 | made | 0.31 | 47.8 deg | +21 cm | +5 cm |
| 0021500051_353 | made | 0.86 | 50.1 deg | +11 cm | +4 cm |
| 0021500051_357 | made | 0.66 | 48.0 deg | +13 cm | -11 cm |
| 0021500069_172 | made | 0.59 | 48.4 deg | +2 cm | +15 cm |
| 0021500069_174 | made | 0.77 | 48.3 deg | -12 cm | -5 cm |
| 0021500069_177 | made | 0.76 | 49.4 deg | -2 cm | -2 cm |
| 0021500069_310 | made | 0.57 | 50.4 deg | -17 cm | +8 cm |
| 0021500069_548 | made | 0.81 | 48.3 deg | +7 cm | +2 cm |
| 0021500069_551 | made | 0.64 | 49.0 deg | -2 cm | -0 cm |
| 0021500083_391 | made | 0.74 | 48.2 deg | -1 cm | -7 cm |
| 0021500092_260 | missed | 0.28 | 46.7 deg | +3 cm | +22 cm |
| 0021500092_264 | made | 0.83 | 48.0 deg | +1 cm | +7 cm |
| 0021500092_361 | made | 0.89 | 48.3 deg | -3 cm | +0 cm |
| 0021500092_532 | made | 0.55 | 49.9 deg | +15 cm | +5 cm |
| 0021500092_534 | made | 0.38 | 49.9 deg | -5 cm | -4 cm |
| 0021500092_538 | made | 0.55 | 48.8 deg | +6 cm | -4 cm |
| 0021500092_540 | made | 0.90 | 47.6 deg | -3 cm | -1 cm |
| 0021500104_97 | made | 0.56 | 49.9 deg | +3 cm | +15 cm |

![rim_top_view](rim_top_view.png)

![arcs_side_view](arcs_side_view.png)

---
Measured from the ball trajectory (physics); ranges from 2906 made NBA free throws; ranking by the trained classifier's what-if.
