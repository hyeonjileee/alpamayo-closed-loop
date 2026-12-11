# Criterion check on the w05 drives (D314): does the cost prefer what the goal asks for?
4582 decisions; cost = expected scene-score loss of the candidate (guard applied); change vs the default 0.5|0.5 k 1 (< 0 = better)

| what happened next | decisions | default cost | oracle change (all) | default at k 0.95 | default at k 1.05 | corr(cost change, 3.2 s advance) | best candidate faster / slower than default |
|---|---|---|---|---|---|---|---|
| front | 22 | 0.4594 | -0.1049 | -0.0440 | +0.0671 | +0.25 | 14% / 36% |
| rear | 76 | 0.4269 | -0.1008 | +0.0263 | -0.0325 | -0.28 | 68% / 7% |
| lateral | 125 | 0.1752 | -0.0464 | -0.0081 | +0.0013 | +0.01 | 40% / 42% |
| partial | 207 | 0.2139 | -0.0249 | +0.0155 | -0.0080 | -0.35 | 72% / 12% |
| near event (5-8 s) | 136 | 0.1729 | -0.0561 | +0.0087 | -0.0141 | -0.09 | 50% / 41% |
| failed later | 306 | 0.1007 | -0.0167 | +0.0050 | +0.0038 | +0.04 | 37% / 22% |
| normal | 3710 | 0.0626 | -0.0145 | +0.0002 | +0.0032 | +0.03 | 47% / 22% |

corr < 0: candidates that get further in 3.2 s cost less (faster preferred); > 0: slower preferred.

Overlaps of the executed plan vs real collisions within 3.6 s (4582 decisions): predicted 106, real 75, both 61
- rear: 41 predicted, 40 real (98%)
- front: 41 predicted, 12 real (29%)
- side: 24 predicted, 9 real (38%)
