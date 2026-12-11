# Holdout b2 (4,628 decisions never used to train or design), deployed final models

| model | configuration | changed | lk picks | realized vs Q3 ± SE | new overlaps | new corridor exits |
|---|---|---|---|---|---|---|
| B_R3 (vfg2b) | mean, all candidates (vfg2b / vfg2hx) | 20.5% | 811 | -0.00003 ± 0.00152 | 27 | 12 |
| BHxd_R3 (heads input) | mean, all candidates (vfg2b / vfg2hx) | 10.8% | 384 | +0.00080 ± 0.00120 | 16 | 13 |
| BHxd_R3 (heads input) | vfg3: agree + collision + lk cooldown 3 | 3.0% | 93 | +0.00059 ± 0.00075 | 1 | 7 |
| BHxd_R3 (heads input) | A: vfg3 without pairs | 3.0% | 93 | +0.00060 ± 0.00075 | 1 | 7 |
| BHxd_R3 (heads input) | B: vfg3 without pairs and lk | 1.0% | 0 | +0.00146 ± 0.00060 | 0 | 7 |
