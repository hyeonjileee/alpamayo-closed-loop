# Front 'lead departing' head (CPU)

samples (ego < 2 m/s, lead within 60 m, all 7 frames present): gcol 942 (departing 198), b1 3709 (departing 1180), b2 3270 (departing 1152); 11618 frames to encode
encoded in 6.2 min
epochs kept (folds, final): [1, 1, 2, 1]; total 23 min

# v2 departure head at the real decision times (closed-loop-like)

## b2: 542 decisions with the ego below 2 m/s in 107 scenes; lead has started (v2 truth) 150, lead gone (v1 truth) 33

threshold-free vs the v2 truth: v2 head AUC 0.895 / AP 0.785; v1 head AUC 0.846 / AP 0.668; old lead-moving logit AUC 0.731 / AP 0.592; old lead speed AUC 0.780 / AP 0.747

| trigger (v2 truth: lead has started) | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 100% | 12% | 0 (0.0%) | 0 / 107 (0%) | 0.0 | 6 / 9 / 65 |
| old B gap + lead-moving head | 73% | 40% | 22 (1.8%) | 14 / 107 (13%) | 0.3 | 20 / 11 / 49 |
| v1 head p > 0.9 | 81% | 31% | 11 (0.9%) | 10 / 107 (9%) | 0.2 | 16 / 14 / 50 |
| v2 head p > 0.5 | 65% | 80% | 64 (5.1%) | 33 / 107 (31%) | 1.0 | 58 / 8 / 14 |
| v2 head p > 0.7 | 73% | 67% | 37 (3.0%) | 21 / 107 (20%) | 0.6 | 46 / 7 / 27 |
| v2 head p > 0.9 | 81% | 49% | 17 (1.4%) | 10 / 107 (9%) | 0.3 | 28 / 15 / 37 |

| trigger (v1 truth: lead gone) | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 50% | 27% | 9 (0.7%) | 9 / 107 (8%) | 0.1 | 7 / 0 / 21 |
| old B gap + lead-moving head | 18% | 45% | 67 (5.4%) | 30 / 107 (28%) | 1.0 | 13 / 1 / 14 |
| v1 head p > 0.9 | 32% | 55% | 39 (3.1%) | 24 / 107 (22%) | 0.6 | 15 / 1 / 12 |
| v2 head p > 0.5 | 14% | 79% | 158 (12.7%) | 66 / 107 (62%) | 2.4 | 22 / 1 / 5 |
| v2 head p > 0.7 | 15% | 61% | 117 (9.4%) | 53 / 107 (50%) | 1.7 | 17 / 0 / 11 |
| v2 head p > 0.9 | 17% | 45% | 75 (6.0%) | 38 / 107 (36%) | 1.1 | 12 / 1 / 15 |

## gcol: 317 decisions with the ego below 2 m/s in 77 scenes; lead has started (v2 truth) 52, lead gone (v1 truth) 17

threshold-free vs the v2 truth: v2 head AUC 0.927 / AP 0.765; v1 head AUC 0.868 / AP 0.653; old lead-moving logit AUC 0.689 / AP 0.296; old lead speed AUC 0.752 / AP 0.578

| trigger (v2 truth: lead has started) | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 76% | 25% | 4 (0.4%) | 4 / 77 (5%) | 0.1 | 8 / 5 / 29 |
| old B gap + lead-moving head | 40% | 42% | 33 (3.6%) | 14 / 77 (18%) | 0.7 | 17 / 2 / 23 |
| v1 head p > 0.9 | 85% | 21% | 2 (0.2%) | 2 / 77 (3%) | 0.0 | 7 / 4 / 31 |
| v2 head p > 0.5 | 58% | 79% | 30 (3.3%) | 18 / 77 (23%) | 0.6 | 32 / 3 / 7 |
| v2 head p > 0.7 | 65% | 65% | 18 (2.0%) | 11 / 77 (14%) | 0.4 | 26 / 3 / 13 |
| v2 head p > 0.9 | 83% | 56% | 6 (0.7%) | 5 / 77 (6%) | 0.1 | 22 / 4 / 16 |

| trigger (v1 truth: lead gone) | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 59% | 59% | 7 (0.8%) | 6 / 77 (8%) | 0.1 | 10 / 0 / 7 |
| old B gap + lead-moving head | 22% | 71% | 43 (4.7%) | 22 / 77 (29%) | 0.9 | 12 / 0 / 5 |
| v1 head p > 0.9 | 77% | 59% | 3 (0.3%) | 3 / 77 (4%) | 0.1 | 10 / 0 / 7 |
| v2 head p > 0.5 | 24% | 100% | 54 (5.9%) | 34 / 77 (44%) | 1.1 | 17 / 0 / 0 |
| v2 head p > 0.7 | 31% | 94% | 36 (3.9%) | 26 / 77 (34%) | 0.7 | 16 / 0 / 1 |
| v2 head p > 0.9 | 34% | 71% | 23 (2.5%) | 20 / 77 (26%) | 0.5 | 12 / 0 / 5 |

## b1: 595 decisions with the ego below 2 m/s in 110 scenes; lead has started (v2 truth) 153, lead gone (v1 truth) 35

threshold-free vs the v2 truth: v2 head AUC 0.945 / AP 0.869; v1 head AUC 0.836 / AP 0.683; old lead-moving logit AUC 0.720 / AP 0.441; old lead speed AUC 0.747 / AP 0.655

| trigger (v2 truth: lead has started) | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 85% | 11% | 3 (0.2%) | 3 / 110 (3%) | 0.0 | 4 / 9 / 63 |
| old B gap + lead-moving head | 53% | 31% | 42 (3.2%) | 22 / 110 (20%) | 0.6 | 14 / 10 / 52 |
| v1 head p > 0.9 | 90% | 23% | 4 (0.3%) | 4 / 110 (4%) | 0.1 | 12 / 12 / 52 |
| v2 head p > 0.5 | 70% | 88% | 58 (4.4%) | 36 / 110 (33%) | 0.8 | 60 / 4 / 12 |
| v2 head p > 0.7 | 77% | 82% | 38 (2.9%) | 24 / 110 (22%) | 0.6 | 53 / 6 / 17 |
| v2 head p > 0.9 | 83% | 68% | 21 (1.6%) | 15 / 110 (14%) | 0.3 | 44 / 10 / 22 |

| trigger (v1 truth: lead gone) | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 45% | 26% | 11 (0.8%) | 7 / 110 (6%) | 0.2 | 8 / 1 / 21 |
| old B gap + lead-moving head | 21% | 54% | 71 (5.4%) | 26 / 110 (24%) | 1.0 | 16 / 0 / 14 |
| v1 head p > 0.9 | 41% | 46% | 23 (1.7%) | 12 / 110 (11%) | 0.3 | 14 / 0 / 16 |
| v2 head p > 0.5 | 17% | 91% | 160 (12.1%) | 62 / 110 (56%) | 2.3 | 27 / 0 / 3 |
| v2 head p > 0.7 | 18% | 83% | 134 (10.2%) | 52 / 110 (47%) | 1.9 | 24 / 0 / 6 |
| v2 head p > 0.9 | 22% | 77% | 98 (7.4%) | 40 / 110 (36%) | 1.4 | 23 / 0 / 7 |

