# Front 'lead departing' head (CPU)

samples (ego < 2 m/s, lead within 60 m, all 7 frames present): gcol 942 (departing 73), b1 3709 (departing 251), b2 3270 (departing 281); 11618 frames to encode
encoded in 6.2 min
epochs kept (folds, final): [3, 1, 7, 2]; total 31 min

## b2: 542 decisions with the ego below 2 m/s (33 with the lead pulling away) in 107 scenes

| trigger | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 50% | 27% | 9 (0.7%) | 9 / 107 (8%) | 0.1 | 7 / 0 / 21 |
| old A gap + speed, 2 in a row | 100% | 9% | 0 (0.0%) | 0 / 107 (0%) | 0.0 | 1 / 2 / 25 |
| old B gap + lead-moving head | 18% | 45% | 67 (5.4%) | 30 / 107 (28%) | 1.0 | 13 / 1 / 14 |
| old B gap + lead-moving head, 2 in a row | 15% | 18% | 33 (2.7%) | 12 / 107 (11%) | 0.5 | 5 / 0 / 23 |
| new depart head p > 0.5 | 25% | 73% | 72 (5.8%) | 35 / 107 (33%) | 1.1 | 20 / 1 / 7 |
| new depart head p > 0.5, 2 in a row | 19% | 24% | 34 (2.7%) | 14 / 107 (13%) | 0.5 | 5 / 2 / 21 |
| new depart head p > 0.7 | 28% | 67% | 57 (4.6%) | 30 / 107 (28%) | 0.9 | 18 / 1 / 9 |
| new depart head p > 0.7, 2 in a row | 19% | 18% | 25 (2.0%) | 12 / 107 (11%) | 0.4 | 3 / 3 / 22 |
| new depart head p > 0.9 | 32% | 55% | 39 (3.1%) | 24 / 107 (22%) | 0.6 | 15 / 1 / 12 |
| new depart head p > 0.9, 2 in a row | 25% | 12% | 12 (1.0%) | 7 / 107 (7%) | 0.2 | 2 / 2 / 24 |
| new speed estimate > 2 m/s and gap 8-40 m | 32% | 39% | 27 (2.2%) | 17 / 107 (16%) | 0.4 | 12 / 1 / 15 |
| new speed estimate > 2 m/s and gap 8-40 m, 2 in a row | 10% | 3% | 9 (0.7%) | 4 / 107 (4%) | 0.1 | 1 / 0 / 27 |

lead within 40 m while stopped: 385 decisions; lead speed error median: old 0.45 m/s, new 0.65 m/s (truth median 0.21)

## gcol: 317 decisions with the ego below 2 m/s (17 with the lead pulling away) in 77 scenes

| trigger | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 59% | 59% | 7 (0.8%) | 6 / 77 (8%) | 0.1 | 10 / 0 / 7 |
| old A gap + speed, 2 in a row | 0% | 0% | 0 (0.0%) | 0 / 77 (0%) | 0.0 | 0 / 0 / 17 |
| old B gap + lead-moving head | 22% | 71% | 43 (4.7%) | 22 / 77 (29%) | 0.9 | 12 / 0 / 5 |
| old B gap + lead-moving head, 2 in a row | 19% | 29% | 21 (2.3%) | 10 / 77 (13%) | 0.4 | 5 / 0 / 12 |
| new depart head p > 0.5 | 47% | 82% | 16 (1.7%) | 14 / 77 (18%) | 0.3 | 14 / 0 / 3 |
| new depart head p > 0.5, 2 in a row | 50% | 12% | 2 (0.2%) | 2 / 77 (3%) | 0.0 | 2 / 0 / 15 |
| new depart head p > 0.7 | 57% | 71% | 9 (1.0%) | 9 / 77 (12%) | 0.2 | 12 / 0 / 5 |
| new depart head p > 0.7, 2 in a row | 100% | 6% | 0 (0.0%) | 0 / 77 (0%) | 0.0 | 1 / 0 / 16 |
| new depart head p > 0.9 | 77% | 59% | 3 (0.3%) | 3 / 77 (4%) | 0.1 | 10 / 0 / 7 |
| new depart head p > 0.9, 2 in a row | 0% | 0% | 0 (0.0%) | 0 / 77 (0%) | 0.0 | 0 / 0 / 17 |
| new speed estimate > 2 m/s and gap 8-40 m | 25% | 24% | 12 (1.3%) | 9 / 77 (12%) | 0.2 | 4 / 0 / 13 |
| new speed estimate > 2 m/s and gap 8-40 m, 2 in a row | 0% | 0% | 3 (0.3%) | 2 / 77 (3%) | 0.1 | 0 / 0 / 17 |

lead within 40 m while stopped: 238 decisions; lead speed error median: old 0.50 m/s, new 0.51 m/s (truth median 0.12)

## b1: 595 decisions with the ego below 2 m/s (35 with the lead pulling away) in 110 scenes

| trigger | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |
|---|---|---|---|---|---|---|
| old A gap + speed | 45% | 26% | 11 (0.8%) | 7 / 110 (6%) | 0.2 | 8 / 1 / 21 |
| old A gap + speed, 2 in a row | 20% | 3% | 4 (0.3%) | 3 / 110 (3%) | 0.1 | 1 / 0 / 29 |
| old B gap + lead-moving head | 21% | 54% | 71 (5.4%) | 26 / 110 (24%) | 1.0 | 16 / 0 / 14 |
| old B gap + lead-moving head, 2 in a row | 19% | 23% | 34 (2.6%) | 13 / 110 (12%) | 0.5 | 5 / 0 / 25 |
| new depart head p > 0.5 | 27% | 66% | 62 (4.7%) | 30 / 110 (27%) | 0.9 | 19 / 1 / 10 |
| new depart head p > 0.5, 2 in a row | 15% | 14% | 29 (2.2%) | 13 / 110 (12%) | 0.4 | 3 / 0 / 27 |
| new depart head p > 0.7 | 33% | 63% | 45 (3.4%) | 20 / 110 (18%) | 0.7 | 18 / 1 / 11 |
| new depart head p > 0.7, 2 in a row | 16% | 11% | 21 (1.6%) | 8 / 110 (7%) | 0.3 | 2 / 0 / 28 |
| new depart head p > 0.9 | 41% | 46% | 23 (1.7%) | 12 / 110 (11%) | 0.3 | 14 / 0 / 16 |
| new depart head p > 0.9, 2 in a row | 22% | 6% | 7 (0.5%) | 4 / 110 (4%) | 0.1 | 1 / 0 / 29 |
| new speed estimate > 2 m/s and gap 8-40 m | 45% | 26% | 11 (0.8%) | 8 / 110 (7%) | 0.2 | 6 / 0 / 24 |
| new speed estimate > 2 m/s and gap 8-40 m, 2 in a row | 60% | 9% | 2 (0.2%) | 2 / 110 (2%) | 0.0 | 0 / 2 / 28 |

lead within 40 m while stopped: 468 decisions; lead speed error median: old 0.44 m/s, new 0.70 m/s (truth median 0.16)

# Lead pulling away from our stopped car: what the CoC says and whether the car goes (decision times)

| pool | departures (decisions) | CoC go-words / stop-words / other | car > 1.5 m/s 1.6 s later | car > 1.5 m/s 3.2 s later | CoC go-words as detector: precision / recall |
|---|---|---|---|---|---|
| b2 | 42 | 6 / 33 / 3 | 16 of 39 | 22 of 38 | 7% / 14% |
|  | stop-words CoCs while the lead pulls away, e.g.: Keep distance to the lead vehicle since it is directly ahead in our la; Stop to yield to the cross-traffic vehicle since it is crossing ahead ; Yield to the cut-in vehicle from the right since it merges into our la; Resume speed since the lane ahead is clear after stopping at the stop ; Stop for the red traffic light since the signal is red; Stop for the red traffic light | | | | |
| gcol | 21 | 2 / 18 / 1 | 18 of 20 | 17 of 19 | 3% / 10% |
|  | stop-words CoCs while the lead pulls away, e.g.: Keep distance to the lead vehicle since it is directly ahead in our la; Keep distance to the lead vehicle since it is moving slowly ahead; Nudge left due to the stopped vehicle blocking the right side of our l; Keep distance to the lead vehicle since it is directly ahead in our la; Keep distance to the lead vehicle since it is directly ahead in our la; Keep distance to the lead vehicle since it is moving slowly ahead | | | | |
| b1 | 46 | 1 / 44 / 1 | 23 of 42 | 23 of 35 | 2% / 2% |
|  | stop-words CoCs while the lead pulls away, e.g.: Keep distance to the lead vehicle since it is directly ahead in our la; Keep distance to the lead vehicle since it is directly ahead in our la; Keep distance to the lead vehicle since it is directly ahead in our la; Keep distance to the lead vehicle since it is directly ahead in our la; Keep distance to the lead vehicle since it is moving slowly ahead; Keep distance to the lead vehicle since it is directly ahead in our la | | | | |
