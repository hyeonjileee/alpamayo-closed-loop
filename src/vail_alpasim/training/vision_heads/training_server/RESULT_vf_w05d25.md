# Value function round 0 (w05d25, D312-D314)
4582 decisions of 360 drives (360 scenes), 75 candidates each (25 pairs x k (0.95, 1.0, 1.05))

## 1. Pair set (oracle = best candidate per decision, mean cost change vs the default 0.5|0.5 k 1; < 0 = better)
- + 0.25|0.25: oracle -0.0101
- + 2|2: oracle -0.0174
- + 0.25|2: oracle -0.0181
- + 2|0.25: oracle -0.0185
- + 0.75|1: oracle -0.0188
- all 25 pairs: oracle -0.0190

default cost components (mean over decisions): p_front 0.0123, p_rear 0.0187, p_lat 0.0393, p_partial 0.0583, coll 0.0240, adv 31.0111, cost 0.0868
PCA explained variance: scene prompt 0.77, scene CoC 1.00, rear 0.38
inputs: 550 per candidate

## 2. Picks out of fold, within the 5 pairs x 3 k (default fixed at 0; switch when the best prediction < -margin)
| margin | picks changed | realized cost change | oracle (5 pairs) | captured | front risk | rear risk | lat risk | partial risk | in-window overlaps (pick / default) | on decisions with oracle gain > 0.02: realized / oracle (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 96.0% | -0.0022 | -0.0188 | 12% | +0.0000 | -0.0006 | +0.0003 | -0.0037 | 104 / 110 | -0.0268 / -0.0893 (774) |
| 0.005 | 57.1% | -0.0022 | -0.0188 | 12% | -0.0003 | -0.0005 | +0.0001 | -0.0032 | 105 / 110 | -0.0243 / -0.0893 (774) |
| 0.01 | 31.4% | -0.0013 | -0.0188 | 7% | +0.0001 | -0.0002 | +0.0001 | -0.0024 | 110 / 110 | -0.0164 / -0.0893 (774) |
| 0.02 | 11.8% | -0.0008 | -0.0188 | 4% | +0.0000 | -0.0001 | -0.0001 | -0.0012 | 106 / 110 | -0.0096 / -0.0893 (774) |
| 0.04 | 3.2% | -0.0000 | -0.0188 | 0% | -0.0001 | +0.0000 | +0.0001 | -0.0002 | 110 / 110 | -0.0021 / -0.0893 (774) |

wrote vf_model_w05d25.npz (pair set ['0.25|0.25', '2|2', '0.25|2', '2|0.25', '0.75|1'])
