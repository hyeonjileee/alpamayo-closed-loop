# Value function round 0 (w05rf, D312-D314)
4582 decisions of 360 drives (360 scenes), 75 candidates each (25 pairs x k (0.95, 1.0, 1.05))

## 1. Pair set (oracle = best candidate per decision, mean cost change vs the default 0.5|0.5 k 1; < 0 = better)
- + 0.5|0.5: oracle -0.0104
- + 2|2: oracle -0.0162
- + 0.25|0.25: oracle -0.0172
- + 0.25|2: oracle -0.0178
- + 2|0.25: oracle -0.0182
- all 25 pairs: oracle -0.0186

default cost components (mean over decisions): p_front 0.0120, p_rear 0.0185, p_lat 0.0394, p_partial 0.0580, coll 0.0231, adv 31.0311, cost 0.0865
PCA explained variance: scene prompt 0.77, scene CoC 1.00, rear 0.38
inputs: 562 per candidate

## 2. Picks out of fold, within the 5 pairs x 3 k (default fixed at 0; switch when the best prediction < -margin)
| margin | picks changed | realized cost change | oracle (5 pairs) | captured | front risk | rear risk | lat risk | partial risk | in-window overlaps (pick / default) | on decisions with oracle gain > 0.02: realized / oracle (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 97.8% | -0.0015 | -0.0182 | 8% | +0.0004 | -0.0008 | -0.0002 | -0.0033 | 104 / 106 | -0.0219 / -0.0861 (765) |
| 0.005 | 58.2% | -0.0012 | -0.0182 | 7% | +0.0002 | -0.0006 | +0.0001 | -0.0029 | 104 / 106 | -0.0192 / -0.0861 (765) |
| 0.01 | 32.4% | -0.0013 | -0.0182 | 7% | -0.0000 | -0.0005 | -0.0001 | -0.0022 | 104 / 106 | -0.0160 / -0.0861 (765) |
| 0.02 | 12.2% | -0.0005 | -0.0182 | 3% | +0.0001 | -0.0002 | -0.0002 | -0.0011 | 105 / 106 | -0.0082 / -0.0861 (765) |
| 0.04 | 2.6% | +0.0000 | -0.0182 | -0% | +0.0000 | +0.0000 | +0.0001 | -0.0001 | 107 / 106 | -0.0017 / -0.0861 (765) |

wrote vf_model_w05rf.npz (pair set ['0.5|0.5', '2|2', '0.25|0.25', '0.25|2', '2|0.25'])
