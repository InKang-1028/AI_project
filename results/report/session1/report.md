# Shooting report

**30 shots analysed** (10 / 30 made). Side + behind camera (left/right measured).

## What to work on (most important first)

1. **Scattered front / back** - fixing this alone: P(made) +18 %p (model what-if)  
   The typical shot is fine (-3 cm), but 30% of your shots were clearly short, 33% clearly long (NBA shots overall: 31% outside the made range). Tip: the typical shot is fine, the shots are not repeatable - slow, identical routine.
2. **Scattered left / right** - fixing this alone: P(made) +15 %p (model what-if)  
   The typical shot is fine (-2 cm), but 20% of your shots were clearly left, 37% clearly right (NBA shots overall: 25% outside the made range). Tip: the typical shot is fine, the shots are not repeatable - slow, identical routine.
3. **Inconsistent release**  
   launch angle varies by +-3.7 deg (a typical NBA shooter: +-1.4 deg); release speed varies by +-0.20 m/s (a typical NBA shooter: +-0.11 m/s); depth varies by +-26 cm (a typical NBA shooter: +-12 cm). Tip: repeat the same routine and rhythm every shot.

## Your typical shot vs. made NBA free throws

| | You (median) | Made NBA free throws (middle 50 %) |
|---|---|---|
| Entry angle | 49.7 deg | 43.6-48.1 deg |
| Depth at rim height (+ short / - long) | -3 cm | -8 to +5 cm |
| Left (+) / right (-) at rim height | -2 cm | -4 to +5 cm |
| Launch angle (at 2.6 m height) | 54.0 deg | 49.7-53.3 deg (depends on your height) |
| Apex height | 4.23 m | 3.91-4.10 m |

## What if (model)

Each shot is re-simulated with one thing changed to the made-NBA median, and the trained classifier scores it.

| Change | Mean P(made) before | after | Shots |
|---|---|---|---|
| Depth to the made median (power) | 0.26 | 0.44 | 30 |
| Entry angle to the made median (arc) | 0.26 | 0.28 | 30 |
| Left/right to the center (aim) | 0.26 | 0.41 | 30 |

## Shots

| Shot | Outcome | P(made) live | Entry angle | Depth | Left/right |
|---|---|---|---|---|---|
| shot02 | made | 0.28 | 50.2 deg | -29 cm | +1 cm |
| shot03 | made | 0.72 | 47.8 deg | +8 cm | +2 cm |
| shot04 | missed | 0.19 | 58.9 deg | +44 cm | -12 cm |
| shot05 | missed | 0.40 | 54.0 deg | -18 cm | +50 cm |
| shot06 | made | 0.37 | 52.5 deg | -12 cm | +4 cm |
| shot07 | made | 0.52 | 60.3 deg | +10 cm | -0 cm |
| shot08 | missed | 0.23 | 62.3 deg | +23 cm | -43 cm |
| shot10 | missed | 0.33 | 56.5 deg | -44 cm | -62 cm |
| shot11 | missed | 0.27 | 56.1 deg | -22 cm | +45 cm |
| shot12 | made | 0.61 | 54.6 deg | +9 cm | +6 cm |
| shot13 | missed | 0.10 | 51.1 deg | +44 cm | -15 cm |
| shot14 | missed | 0.14 | 45.9 deg | +22 cm | -61 cm |
| shot15 | missed | 0.29 | 49.4 deg | +15 cm | -87 cm |
| shot16 | missed | 0.09 | 51.6 deg | +57 cm | +11 cm |
| shot17 | missed | 0.22 | 47.8 deg | +21 cm | -37 cm |
| shot19 | missed | 0.30 | 47.5 deg | +24 cm | -32 cm |
| shot20 | missed | 0.23 | 48.0 deg | -28 cm | +6 cm |
| shot21 | missed | 0.14 | 53.4 deg | +47 cm | +1 cm |
| shot22 | missed | 0.39 | 47.2 deg | -17 cm | +2 cm |
| shot23 | made | 0.61 | 49.1 deg | +6 cm | -6 cm |
| shot24 | missed | 0.26 | 48.4 deg | -21 cm | +51 cm |
| shot25 | made | 0.47 | 45.3 deg | -12 cm | -3 cm |
| shot26 | missed | 0.35 | 46.9 deg | +6 cm | -31 cm |
| shot27 | missed | 0.23 | 49.2 deg | -24 cm | +52 cm |
| shot28 | made | 0.57 | 46.9 deg | +1 cm | -1 cm |
| shot29 | missed | 0.17 | 47.6 deg | -33 cm | -21 cm |
| shot30 | made | 0.40 | 49.6 deg | -9 cm | -4 cm |
| shot31 | missed | 0.35 | 52.4 deg | -13 cm | +35 cm |
| shot32 | missed | 0.30 | 50.0 deg | -6 cm | -31 cm |
| shot33 | made | 0.39 | 49.8 deg | -15 cm | -7 cm |

![rim_top_view](rim_top_view.png)

![arcs_side_view](arcs_side_view.png)

---
Measured from the ball trajectory (physics); ranges from 2906 made NBA free throws; ranking by the trained classifier's what-if.
