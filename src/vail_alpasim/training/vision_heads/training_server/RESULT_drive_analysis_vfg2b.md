# vfg2b_cd0 open-loop driving analysis (g2, out-of-fold picks)

9343 decisions in 727 scenes. The value function changed the Q3 plan in 21.1% of decisions (Pareto, margin 0.01, no cooldown). All numbers below are vs the Q3 plan of the same decision; realized cost = expected scene-score loss (lower is better), GT = distance to the human path (lower is closer).

## 1. What it picks
| pick | decisions | share | realized cost change ± SE | harmful (> +0.005) | helpful (< -0.005) | GT change (m) | sideways at 3.2 s (m) | ahead at 3.2 s (m) |
|---|---|---|---|---|---|---|---|---|
| keep Q3 | 7367 | 78.9% | +0.0000 ± 0.0000 | 0% | 0% | +0.0000 ± 0.0000 | 0.00 | +0.00 |
| lk | 1694 | 18.1% | -0.0277 ± 0.0042 | 24% | 55% | -0.2828 ± 0.0196 | 1.04 | +0.86 |
| go | 117 | 1.3% | +0.0115 ± 0.0365 | 25% | 68% | -0.5949 ± 0.1002 | 1.26 | +6.03 |
| ts | 21 | 0.2% | -0.0214 ± 0.0256 | 19% | 33% | -0.5132 ± 0.3706 | 2.21 | -3.55 |
| Q3 re-timed | 6 | 0.1% | +0.0216 ± 0.0190 | 33% | 33% | -0.1579 ± 0.1173 | 0.10 | -0.22 |
| pair | 138 | 1.5% | -0.0010 ± 0.0072 | 20% | 38% | -0.0421 ± 0.0547 | 0.30 | +2.24 |

k of the picks: 0.95 497, 1.0 345, 1.05 1134; pairs picked: 0.25|0.25 16, 0.25|2 12, 2|0.25 46, 2|2 64
Total realized change over all decisions -0.0049 ± 0.0009 (= the -0.0049 of the variant table); from lk -0.00503, go +0.00014, ts -0.00005, pairs -0.00001, Q3 re-timed +0.00001

Risk components of the picks (mean change vs Q3; negative = less risk): lk: p_front +0.0019, p_rear -0.0044, p_lat -0.0283, p_partial -0.0099, coll +0.0136; go: p_front +0.0117, p_rear -0.0448, p_lat +0.0514, p_partial -0.1289, coll +0.0085; ts: p_front -0.0002, p_rear +0.0015, p_lat -0.0438, p_partial +0.0524, coll +0.0000; pair: p_front +0.0032, p_rear -0.0055, p_lat +0.0075, p_partial -0.0172, coll -0.0072

## 2. By situation
| situation | decisions | changed | lk / go / ts / pair / re-timed | realized change ± SE (all decisions) | GT change (all) |
|---|---|---|---|---|---|
| stopped (go exists) | 734 | 19% | 18 / 117 / 0 / 3 / 0 | +0.0003 ± 0.0062 | -0.1034 ± 0.0186 |
| plan off the route lane (lk shifts > 1 m) | 2185 | 37% | 695 / 44 / 16 / 60 / 1 | -0.0154 ± 0.0033 | -0.1928 ± 0.0151 |
| turn ahead (ts cuts > 0.5 m) | 700 | 41% | 267 / 0 / 12 / 9 / 2 | -0.0201 ± 0.0055 | -0.1709 ± 0.0261 |
| CoC: lane change / nudge / merge | 2157 | 20% | 380 / 6 / 1 / 36 / 0 | -0.0053 ± 0.0021 | -0.0397 ± 0.0079 |
| CoC: stop / yield / wait | 2100 | 13% | 150 / 109 / 1 / 16 / 2 | -0.0021 ± 0.0025 | -0.0586 ± 0.0077 |
| lead within 30 m | 2608 | 14% | 303 / 24 / 3 / 35 / 2 | -0.0048 ± 0.0018 | -0.0403 ± 0.0057 |
| follower within 30 m | 2831 | 17% | 404 / 30 / 2 / 54 / 2 | -0.0030 ± 0.0014 | -0.0388 ± 0.0064 |
| side lane occupied (10 m) | 1610 | 14% | 165 / 29 / 1 / 21 / 2 | +0.0001 ± 0.0021 | -0.0181 ± 0.0070 |
| human moves sideways > 1 m in 3.2 s | 620 | 34% | 194 / 0 / 3 / 10 / 1 | -0.0024 ± 0.0045 | -0.0515 ± 0.0197 |
| everything else | 2189 | 19% | 379 / 0 / 1 / 26 / 1 | -0.0023 ± 0.0004 | -0.0277 ± 0.0055 |

## 3. Intent checks

**lk (lane keep: meant to stop drifting out of the lane / lateral exits)**
- Q3 plan leaves the corridor within 3.2 s in 403 decisions; the VF picked lk in 147 of them; the picked plan stays inside in 51 of the 172 changed ones (lk 46). Exits the pick creates where Q3 stayed inside: 6.
- lk picks move the 3.2 s point 1.04 m sideways on average; GT distance -0.2828 ± 0.0196 m; p_lat -0.0283.
- When the human himself moves sideways > 1 m (lane change / avoid): lk picked 194 times; closer to the human 88, farther 84 (the D329/D333 'wrong block' check: right 88 vs wrong 84); realized -0.0060 ± 0.0142.
- Toward a truly occupied side lane (10 m) by > 0.3 m: lk 42, pairs 3, all picks 49 (realized +0.0131 ± 0.0505; p_side change +0.0388).

**go (start: meant to fix 'stands still while the human drives off')**
- Stopped decisions 734: the human is moving / far ahead in 298, the human also stands in 436.
- go picked: 47 of 298 when the human goes (16%), 70 of 436 when the human stands (16%).
- Realized when picked: human goes -0.0806 ± 0.0763 (p_partial -0.2307, p_rear -0.0967); human stands +0.0733 ± 0.0310 (p_front +0.0392).
- Lead standing within 10 m: 339 decisions, go picked 10 (realized +0.0585 ± 0.2120). Missed starts (human goes, go available and truly better by > 0.005, not picked): 126.

**ts (turn slow: meant for running into turns too fast)**
- Turn decisions 700: ts picked 12 (2%); realized -0.0214 ± 0.0256; p_lat -0.0438; ahead at 3.2 s -3.55 m. The guard v5e turn-follow (not the VF) is what bends no-turn plans into the turn.

**pair switches during lateral CoCs (vfg1p's 3 lateral exits came from these)**
- Pair picks 138; during lane change / nudge / merge CoCs 36 (realized -0.0153 ± 0.0094, p_lat +0.0033); other 102 (realized +0.0040 ± 0.0091).
- Any pick during lateral CoCs: 423 of 2157 (20%); realized -0.0269 ± 0.0109; corridor exits created 3.

**Pareto rule and calibration (predicted vs realized for the picks)**
- predicted -1.00 .. -0.05: 51 picks, predicted mean -0.0673, realized -0.1629 ± 0.0451
- predicted -0.05 .. -0.03: 247 picks, predicted mean -0.0363, realized -0.0142 ± 0.0179
- predicted -0.03 .. -0.02: 449 picks, predicted mean -0.0241, realized -0.0298 ± 0.0089
- predicted -0.02 .. -0.01: 1229 picks, predicted mean -0.0143, realized -0.0170 ± 0.0044
- Decisions where some candidate was predicted cheaper by > 0.01 but Pareto kept Q3 (its GT head predicted farther from the human): 786; the best-predicted one would have realized -0.0128 ± 0.0054 there.

**no cooldown: consecutive switches**
- 64% of the switches follow a switch at the previous decision; realized first switch -0.0117 ± 0.0071, consecutive -0.0299 ± 0.0053.

## 4. Largest single effects (open loop)
| | scene | t (s) | pick | realized | GT (m) | CoC | situation |
|---|---|---|---|---|---|---|---|
| worst | 2517eae8 | 16.0 | go k1.05 | +1.265 | +0.25 | Keep distance to the lead vehicle since it is stopped ahead | stopped, plan off the route lane, CoC: stop / yield / wait, lead withi |
| worst | ff3ded58 | 3.2 | lk k1.05 | +1.210 | +0.27 | Keep lane since the lane is clear ahead | plan off the route lane |
| worst | 1a394766 | 14.4 | lk k1.0 | +1.196 | +1.40 | Change lane to the left due to slow lead traffic in our lane | plan off the route lane, CoC: lane change / nudge / merge, lead within |
| worst | 0ac2b5ac | 10.3 | go k1.05 | +0.895 | +0.34 | Stop to yield to the cross-traffic since a vehicle is crossi | stopped, CoC: stop / yield / wait |
| worst | 743997a7 | 6.4 | 2|2 k1.05 | +0.827 | +0.09 | Keep distance to the lead vehicle since it is directly ahead | plan off the route lane, turn ahead, follower within 30 m, side lane o |
| worst | 5debfbf6 | 15.9 | lk k1.05 | +0.823 | +1.33 | Lane change to the left due to the right lane splitting into | plan off the route lane, turn ahead, CoC: lane change / nudge / merge |
| worst | 30930c26 | 7.1 | go k1.0 | +0.777 | -0.11 | Stop for the red traffic light since it is red | stopped, CoC: stop / yield / wait |
| worst | 30930c26 | 16.7 | go k1.05 | +0.776 | +0.27 | Stop for the red traffic light since it is red | stopped, CoC: stop / yield / wait |
| best | 9e1baa2e | 8.4 | lk k0.95 | -1.523 | -0.33 | Nudge left due to the stopped vehicle blocking the right sid | CoC: lane change / nudge / merge, CoC: stop / yield / wait, lead withi |
| best | 9e1baa2e | 5.2 | lk k0.95 | -1.493 | +0.20 | Nudge right due to an oncoming vehicle | CoC: lane change / nudge / merge, follower within 30 m, side lane occu |
| best | 97a2e621 | 16.0 | go k1.05 | -1.280 | -3.38 | Keep distance to the cut-in vehicle since it merges into our | stopped, plan off the route lane, CoC: lane change / nudge / merge |
| best | 97a2e621 | 17.6 | go k1.05 | -1.280 | -3.38 | Nudge left due to stopped vehicles blocking the right side o | stopped, plan off the route lane, CoC: lane change / nudge / merge, Co |
| best | 8f8d5705 | 13.2 | go k1.05 | -1.031 | -1.98 | Stop to keep distance to the lead vehicle since it is stoppe | stopped, plan off the route lane, CoC: stop / yield / wait, lead withi |
| best | 8f8d5705 | 14.8 | go k1.05 | -1.027 | -2.01 | Stop to keep distance to the lead vehicle since it is stoppe | stopped, plan off the route lane, CoC: stop / yield / wait, lead withi |
| best | 29fb826a | 9.3 | lk k0.95 | -0.994 | -2.40 | Keep distance to the cut-in vehicle since it merges into our | plan off the route lane, CoC: lane change / nudge / merge |
| best | 8f8d5705 | 16.4 | go k1.05 | -0.994 | -2.01 | Stop to keep distance to the lead vehicle since it is stoppe | stopped, plan off the route lane, CoC: stop / yield / wait, lead withi |
