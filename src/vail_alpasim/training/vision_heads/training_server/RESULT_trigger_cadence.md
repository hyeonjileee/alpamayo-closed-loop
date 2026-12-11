# Head triggers at the real decision times (closed-loop-like, every ~1.6 s; a firing holds 1.6 s)

## b2: 4294 decisions with heads and truth in 370 scenes (median 1.6 s apart)

| trigger | precision | recall | false firings (share of decisions) | scenes with >= 1 false firing | forced-wrong seconds per scene | true episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| rear A gap / closing (rear TTC < 4 s, 135 true) | 65% | 65% | 48 (1.1%) | 35 / 370 (9%) | 0.2 | 26 / 21 / 12 |
| rear A gap / closing, 2 in a row | 66% | 33% | 23 (0.5%) | 18 / 370 (5%) | 0.1 | 5 / 22 / 32 |
| rear B TTC<6 head p > 0.5 (rear TTC < 4 s, 135 true) | 34% | 96% | 245 (5.7%) | 116 / 370 (31%) | 1.1 | 55 / 1 / 3 |
| rear B TTC<6 head p > 0.5, 2 in a row | 50% | 76% | 100 (2.3%) | 58 / 370 (16%) | 0.4 | 29 / 20 / 10 |
| rear C TTC<6 head p > 0.8 (rear TTC < 4 s, 135 true) | 45% | 92% | 152 (3.5%) | 84 / 370 (23%) | 0.7 | 50 / 5 / 4 |
| rear C TTC<6 head p > 0.8, 2 in a row | 58% | 66% | 64 (1.5%) | 43 / 370 (12%) | 0.3 | 20 / 22 / 17 |
| lead A gap + speed (lead gone while stopped, 33 true of 657) | 50% | 27% | 9 (0.2%) | 9 / 138 (7%) | 0.1 | 7 / 0 / 21 |
| lead A gap + speed, 2 in a row | 100% | 9% | 0 (0.0%) | 0 / 138 (0%) | 0.0 | 1 / 2 / 25 |
| lead B gap + lead-moving head (lead gone while stopped, 33 true of 657) | 18% | 45% | 67 (1.6%) | 30 / 138 (22%) | 0.8 | 13 / 1 / 14 |
| lead B gap + lead-moving head, 2 in a row | 15% | 18% | 33 (0.8%) | 12 / 138 (9%) | 0.4 | 5 / 0 / 23 |

## gcol: 4453 decisions with heads and truth in 372 scenes (median 1.6 s apart)

| trigger | precision | recall | false firings (share of decisions) | scenes with >= 1 false firing | forced-wrong seconds per scene | true episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| rear A gap / closing (rear TTC < 4 s, 133 true) | 53% | 35% | 41 (0.9%) | 22 / 372 (6%) | 0.2 | 12 / 16 / 25 |
| rear A gap / closing, 2 in a row | 58% | 16% | 15 (0.3%) | 9 / 372 (2%) | 0.1 | 2 / 15 / 36 |
| rear B TTC<6 head p > 0.5 (rear TTC < 4 s, 133 true) | 29% | 65% | 213 (4.8%) | 79 / 372 (21%) | 0.9 | 24 / 15 / 14 |
| rear B TTC<6 head p > 0.5, 2 in a row | 36% | 46% | 108 (2.4%) | 42 / 372 (11%) | 0.5 | 13 / 15 / 25 |
| rear C TTC<6 head p > 0.8 (rear TTC < 4 s, 133 true) | 38% | 58% | 128 (2.9%) | 58 / 372 (16%) | 0.6 | 21 / 13 / 19 |
| rear C TTC<6 head p > 0.8, 2 in a row | 52% | 41% | 51 (1.1%) | 28 / 372 (8%) | 0.2 | 12 / 14 / 27 |
| lead A gap + speed (lead gone while stopped, 17 true of 435) | 59% | 59% | 7 (0.2%) | 6 / 112 (5%) | 0.1 | 10 / 0 / 7 |
| lead A gap + speed, 2 in a row | 0% | 0% | 0 (0.0%) | 0 / 112 (0%) | 0.0 | 0 / 0 / 17 |
| lead B gap + lead-moving head (lead gone while stopped, 17 true of 435) | 22% | 71% | 43 (1.0%) | 22 / 112 (20%) | 0.6 | 12 / 0 / 5 |
| lead B gap + lead-moving head, 2 in a row | 19% | 29% | 21 (0.5%) | 10 / 112 (9%) | 0.3 | 5 / 0 / 12 |

## b1: 4207 decisions with heads and truth in 365 scenes (median 1.6 s apart)

| trigger | precision | recall | false firings (share of decisions) | scenes with >= 1 false firing | forced-wrong seconds per scene | true episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| rear A gap / closing (rear TTC < 4 s, 120 true) | 59% | 32% | 27 (0.6%) | 18 / 365 (5%) | 0.1 | 13 / 12 / 33 |
| rear A gap / closing, 2 in a row | 54% | 12% | 12 (0.3%) | 11 / 365 (3%) | 0.1 | 0 / 10 / 48 |
| rear B TTC<6 head p > 0.5 (rear TTC < 4 s, 120 true) | 28% | 68% | 205 (4.9%) | 93 / 365 (25%) | 0.9 | 36 / 5 / 17 |
| rear B TTC<6 head p > 0.5, 2 in a row | 36% | 42% | 91 (2.2%) | 46 / 365 (13%) | 0.4 | 11 / 18 / 29 |
| rear C TTC<6 head p > 0.8 (rear TTC < 4 s, 120 true) | 41% | 62% | 107 (2.5%) | 61 / 365 (17%) | 0.5 | 32 / 5 / 21 |
| rear C TTC<6 head p > 0.8, 2 in a row | 53% | 38% | 41 (1.0%) | 29 / 365 (8%) | 0.2 | 8 / 18 / 32 |
| lead A gap + speed (lead gone while stopped, 35 true of 712) | 45% | 26% | 11 (0.3%) | 7 / 140 (5%) | 0.1 | 8 / 1 / 21 |
| lead A gap + speed, 2 in a row | 20% | 3% | 4 (0.1%) | 3 / 140 (2%) | 0.0 | 1 / 0 / 29 |
| lead B gap + lead-moving head (lead gone while stopped, 35 true of 712) | 21% | 54% | 73 (1.7%) | 27 / 140 (19%) | 0.8 | 16 / 0 / 14 |
| lead B gap + lead-moving head, 2 in a row | 19% | 23% | 35 (0.8%) | 14 / 140 (10%) | 0.4 | 5 / 0 / 25 |

