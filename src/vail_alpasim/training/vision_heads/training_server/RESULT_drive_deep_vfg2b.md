# vfg2b_cd0 open loop, deeper checks (g2 out-of-fold picks)

## A. lk: where the collision rise comes from
lk picks 1694: new overlaps (Q3 none, pick overlaps within 3.2 s) 29, removed (Q3 overlaps, pick none) 6
- front: new 16, removed 1
- rear: new 1, removed 3
- side: new 12, removed 2

| lk with k | picks | realized ± SE | GT (m) | new overlaps front / rear / side | removed | ahead at 3.2 s vs Q3 (m) |
|---|---|---|---|---|---|---|
| 0.95 | 435 | -0.0512 ± 0.0097 | -0.4516 ± 0.0418 | 2 / 1 / 2 | 3 | -1.53 |
| 1.0 | 322 | -0.0208 ± 0.0096 | -0.2336 ± 0.0417 | 2 / 0 / 4 | 0 | -0.00 |
| 1.05 | 937 | -0.0192 ± 0.0052 | -0.2214 ± 0.0255 | 12 / 0 / 6 | 3 | +1.96 |

lk when the human moves sideways > 1 m: 194 picks, new overlaps 7 (side 1), realized -0.0060 ± 0.0142; human stays in lane: 1500 picks, new overlaps 22, realized -0.0305 ± 0.0044
- lk, CoC says change lane, human moves > 1 m: 27 picks, realized -0.0013 ± 0.0482, GT +0.0912 ± 0.1548, new overlaps 2
- lk, CoC says change lane, human stays: 134 picks, realized +0.0117 ± 0.0151, GT -0.3246 ± 0.0767, new overlaps 4
- lk, CoC says nudge, human moves > 1 m: 21 picks, realized +0.0426 ± 0.0256, GT -0.0947 ± 0.1691, new overlaps 2
- lk, CoC says nudge, human stays: 150 picks, realized -0.0408 ± 0.0179, GT -0.0888 ± 0.0483, new overlaps 3
- lk, other CoC, human moves > 1 m: 146 picks, realized -0.0139 ± 0.0162, GT -0.1898 ± 0.0692, new overlaps 3
- lk, other CoC, human stays: 1216 picks, realized -0.0339 ± 0.0047, GT -0.3249 ± 0.0232, new overlaps 15

## B. go: CoC type, true lead gap and speed
| CoC when stopped | stopped decisions | human goes | go picked when human goes (realized) | human stands | go picked when human stands (realized) |
|---|---|---|---|---|---|
| red light | 246 | 80 | 25 (+0.0935 ± 0.0892) | 166 | 50 (+0.0096 ± 0.0207) |
| yield / cross traffic / pedestrian | 77 | 48 | 12 (+0.0181 ± 0.1007) | 29 | 11 (+0.1765 ± 0.0996) |
| stopped lead / keep distance / queue | 394 | 157 | 7 (-0.8440 ± 0.1715) | 237 | 7 (+0.3923 ± 0.1683) |
| other | 17 | 13 | 3 (-0.1459 ± 0.0320) | 4 | 2 (-0.0187 ± 0.0029) |

True lead (truth tracks) at stopped decisions:
| lead | stopped decisions | human goes | go picked: human goes / stands | realized when picked: human goes / stands |
|---|---|---|---|---|
| no lead within 30 m | 309 | 123 | 38 / 55 | -0.0206 ± 0.0795 / +0.0236 ± 0.0247 |
| moving lead (> 0.5 m/s) < 30 m | 67 | 38 | 5 / 7 | -0.1679 ± 0.2688 / +0.1589 ± 0.1074 |
| stopped lead < 8 m | 320 | 119 | 3 / 7 | -0.7204 ± 0.2371 / +0.3923 ± 0.1683 |
| stopped lead 8-15 m | 34 | 18 | 1 / 0 | -0.0063 ± 0.0000 / - |
| stopped lead 15-30 m | 4 | 0 | 0 / 1 | - / -0.0244 ± 0.0000 |
- no lead within 30 m: go available in 309; the best go is truly better than Q3 by > 0.005 in 229 (human goes 85), worse by > 0.005 in 65
- moving lead (> 0.5 m/s) < 30 m: go available in 67; the best go is truly better than Q3 by > 0.005 in 31 (human goes 19), worse by > 0.005 in 35
- stopped lead < 8 m: go available in 320; the best go is truly better than Q3 by > 0.005 in 78 (human goes 39), worse by > 0.005 in 236
- stopped lead 8-15 m: go available in 34; the best go is truly better than Q3 by > 0.005 in 21 (human goes 14), worse by > 0.005 in 12
- stopped lead 15-30 m: go available in 4; the best go is truly better than Q3 by > 0.005 in 3 (human goes 0), worse by > 0.005 in 1

go picks 117: new overlaps 4 (front 2, rear 0, side 2), removed 3

## C. No cooldown: flip-flops
- switch / keep / switch at three decisions in a row: 114 times (6% of switches)
- consecutive lk picks 1082; sideways direction (> 0.3 m each) reverses between them 26 times
- runs of consecutive switches: 714, median length 2, 90th pct 6, longest 12

## D. k of the picks
| k | picks | realized ± SE | ahead at 3.2 s vs Q3 (m) | p_front | p_rear | new overlaps front / rear |
|---|---|---|---|---|---|---|
| 0.95 | 497 | -0.0411 ± 0.0092 | -1.37 | -0.0040 | +0.0035 | 3 / 1 |
| 1.0 | 345 | -0.0203 ± 0.0094 | +0.10 | -0.0018 | -0.0105 | 2 / 0 |
| 1.05 | 1134 | -0.0164 ± 0.0055 | +2.06 | +0.0065 | -0.0102 | 13 / 0 |

## E. gcol vs b1
- gcol: 4822 decisions, changed 22.8%, realized -0.0042 ± 0.0012, GT -0.0827 ± 0.0060; lk 944 (-0.0228 ± 0.0052), go 57 (+0.0359 ± 0.0557)
- b1: 4521 decisions, changed 19.4%, realized -0.0057 ± 0.0013, GT -0.0370 ± 0.0057; lk 750 (-0.0339 ± 0.0070), go 60 (-0.0117 ± 0.0474)
(side-lane truth exists only for b1: the 'side lane occupied' rows of RESULT_drive_analysis_vfg2b.md cover b1 decisions only)
