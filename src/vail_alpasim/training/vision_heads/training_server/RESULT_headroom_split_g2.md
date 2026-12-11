# Where the switching headroom is (g2, all deployed candidates; oracle = best candidate by realized label)

| decisions | n | share | oracle gain (sum share) | oracle gain per decision | VF (B_R3 OOF) realized per decision | VF switches |
|---|---|---|---|---|---|---|
| Q3 plan fails within 3.2 s (front/side overlap or corridor exit) | 476 | 5.1% | 29% | -0.2053 | -0.0864 | 39% |
|   of which overlap front/side | 78 | 0.8% | 7% | -0.2921 | -0.0668 | 22% |
|   of which corridor exit | 398 | 4.3% | 23% | -0.1883 | -0.0903 | 43% |
| Q3 plan: high rear-end risk (p_rear > 0.3), no failure | 115 | 1.2% | 5% | -0.1567 | -0.0011 | 23% |
| everything else (Q3 plan fine) | 8752 | 93.7% | 65% | -0.0248 | -0.0006 | 20% |

oracle total -0.0356 per decision; the oracle's 'gain' in the fine decisions is mostly picking the luckiest of ~20 near-identical noisy labels

## Same split on the b2 HOLDOUT (deployed final models, mean Pareto m0.01)

| decisions | n | share | oracle per decision | B_R3 realized per decision (switches) | BHxd realized per decision (switches) |
|---|---|---|---|---|---|
| Q3 plan fails within 3.2 s | 425 | 9.2% | -0.1855 | -0.0531 ± 0.0098 (42%) | -0.0213 ± 0.0068 (24%) |
| Q3 high rear-end risk | 47 | 1.0% | -0.2077 | -0.0558 ± 0.0286 (32%) | -0.0781 ± 0.0265 (32%) |
| Q3 plan fine | 4156 | 89.8% | -0.0256 | +0.0060 ± 0.0013 (18%) | +0.0039 ± 0.0011 (9%) |
