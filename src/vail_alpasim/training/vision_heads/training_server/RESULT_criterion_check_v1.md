# Criterion check on the w05 drives (D314): does the cost prefer what the goal asks for?
4582 decisions; cost = expected scene-score loss of the candidate (guard applied); change vs the default 0.5|0.5 k 1 (< 0 = better)

| what happened next | decisions | default cost | oracle change (all) | default at k 0.95 | default at k 1.05 | corr(cost change, 3.2 s advance) | best candidate faster / slower than default |
|---|---|---|---|---|---|---|---|
| front | 22 | 0.4690 | -0.1038 | -0.0413 | +0.0589 | +0.25 | 14% / 36% |
| rear | 76 | 0.4281 | -0.1004 | +0.0264 | -0.0337 | -0.28 | 67% / 7% |
| lateral | 125 | 0.1289 | -0.0360 | -0.0040 | +0.0022 | -0.01 | 52% / 32% |
| partial | 207 | 0.2101 | -0.0236 | +0.0158 | -0.0085 | -0.35 | 73% / 10% |
| near event (5-8 s) | 136 | 0.1659 | -0.0509 | +0.0142 | -0.0131 | -0.12 | 59% / 34% |
| failed later | 306 | 0.0966 | -0.0177 | +0.0067 | +0.0011 | +0.01 | 44% / 15% |
| normal | 3710 | 0.0652 | -0.0145 | +0.0004 | +0.0026 | +0.02 | 50% / 19% |

corr < 0: candidates that get further in 3.2 s cost less (faster preferred); > 0: slower preferred.

Overlaps of the executed plan vs real collisions within 3.6 s (4582 decisions): predicted 106, real 75, both 61
- rear: 41 predicted, 40 real (98%)
- front: 41 predicted, 12 real (29%)
- side: 24 predicted, 9 real (38%)
