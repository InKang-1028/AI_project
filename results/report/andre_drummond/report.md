# Shooting report

**39 shots analysed** (19 / 39 made). Side + behind camera (left/right measured).

## What to work on (most important first)

1. **Often long** - fixing this alone: P(made) +26 %p (model what-if)  
   The typical shot is fine (-7 cm), but 8% of your shots were clearly short, 36% clearly long (NBA shots overall: 31% outside the made range). Tip: take a little power off, keep the same arc.
2. **Scattered left / right** - fixing this alone: P(made) +14 %p (model what-if)  
   The typical shot is fine (-1 cm), but 26% of your shots were clearly left, 18% clearly right (NBA shots overall: 25% outside the made range). Tip: the typical shot is fine, the shots are not repeatable - slow, identical routine.

## Your typical shot vs. made NBA free throws

| | You (median) | Made NBA free throws (middle 50 %) |
|---|---|---|
| Entry angle | 48.3 deg | 43.6-48.1 deg |
| Depth at rim height (+ short / - long) | -7 cm | -8 to +5 cm |
| Left (+) / right (-) at rim height | -1 cm | -4 to +5 cm |
| Launch angle (at 2.6 m height) | 53.3 deg | 49.7-53.3 deg (depends on your height) |
| Apex height | 4.12 m | 3.91-4.10 m |

## What if (model)

Each shot is re-simulated with one thing changed to the made-NBA median, and the trained classifier scores it.

| Change | Mean P(made) before | after | Shots |
|---|---|---|---|
| Depth to the made median (power) | 0.43 | 0.69 | 39 |
| Entry angle to the made median (arc) | 0.43 | 0.44 | 39 |
| Left/right to the center (aim) | 0.43 | 0.57 | 39 |

## Shots

| Shot | Outcome | P(made) live | Entry angle | Depth | Left/right |
|---|---|---|---|---|---|
| 0021500001_37 | missed | 0.44 | 47.1 deg | -8 cm | +7 cm |
| 0021500001_39 | missed | 0.55 | 48.9 deg | -11 cm | -10 cm |
| 0021500001_312 | made | 0.64 | 48.3 deg | -4 cm | -5 cm |
| 0021500001_314 | missed | 0.44 | 49.5 deg | -24 cm | +6 cm |
| 0021500001_329 | made | 0.55 | 44.9 deg | +6 cm | -6 cm |
| 0021500001_331 | made | 0.86 | 47.5 deg | -7 cm | +5 cm |
| 0021500001_336 | made | 0.84 | 48.7 deg | +2 cm | +5 cm |
| 0021500001_339 | made | 0.48 | 50.5 deg | -3 cm | -7 cm |
| 0021500001_510 | made | 0.30 | 49.8 deg | -38 cm | -6 cm |
| 0021500001_512 | missed | 0.33 | 48.7 deg | -27 cm | +26 cm |
| 0021500007_74 | made | 0.64 | 45.7 deg | -7 cm | -2 cm |
| 0021500007_77 | made | 0.51 | 46.1 deg | -4 cm | -12 cm |
| 0021500007_86 | made | 0.50 | 48.7 deg | +7 cm | -1 cm |
| 0021500007_88 | made | 0.70 | 47.5 deg | -5 cm | -2 cm |
| 0021500007_216 | made | 0.52 | 46.5 deg | +14 cm | +2 cm |
| 0021500007_218 | made | 0.24 | 49.5 deg | +11 cm | -4 cm |
| 0021500007_238 | missed | 0.23 | 46.2 deg | -39 cm | -16 cm |
| 0021500007_284 | missed | 0.18 | 44.3 deg | -38 cm | +15 cm |
| 0021500025_179 | missed | 0.24 | 49.8 deg | -29 cm | +24 cm |
| 0021500025_182 | made | 0.49 | 46.9 deg | -2 cm | -15 cm |
| 0021500025_207 | missed | 0.53 | 48.1 deg | -4 cm | +20 cm |
| 0021500025_209 | missed | 0.30 | 48.6 deg | -21 cm | +12 cm |
| 0021500025_438 | made | 0.81 | 38.1 deg | +2 cm | -7 cm |
| 0021500025_441 | made | 0.58 | 48.5 deg | -7 cm | -8 cm |
| 0021500025_570 | missed | 0.46 | 49.6 deg | -17 cm | -8 cm |
| 0021500025_572 | made | 0.62 | 47.7 deg | +2 cm | -7 cm |
| 0021500054_324 | made | 0.53 | 49.9 deg | +14 cm | -4 cm |
| 0021500054_328 | missed | 0.24 | 47.7 deg | -17 cm | +21 cm |
| 0021500082_199 | missed | 0.61 | 49.7 deg | -12 cm | -22 cm |
| 0021500082_242 | missed | 0.27 | 48.8 deg | -40 cm | +0 cm |
| 0021500082_247 | made | 0.76 | 51.2 deg | -9 cm | +0 cm |
| 0021500082_337 | missed | 0.15 | 46.6 deg | -39 cm | +12 cm |
| 0021500082_339 | missed | 0.22 | 48.0 deg | -30 cm | +16 cm |
| 0021500082_367 | missed | 0.32 | 47.6 deg | +3 cm | -26 cm |
| 0021500082_369 | made | 0.67 | 49.2 deg | +11 cm | -0 cm |
| 0021500082_487 | missed | 0.36 | 48.0 deg | -22 cm | +25 cm |
| 0021500082_489 | missed | 0.27 | 46.8 deg | -21 cm | +19 cm |
| 0021500082_507 | missed | 0.36 | 51.0 deg | +3 cm | -22 cm |
| 0021500082_509 | missed | 0.26 | 52.6 deg | +13 cm | -1 cm |

![rim_top_view](rim_top_view.png)

![arcs_side_view](arcs_side_view.png)

---
Measured from the ball trajectory (physics); ranges from 2906 made NBA free throws; ranking by the trained classifier's what-if.
