fold 0: threshold chosen on inner scenes 0.7 (inner realized -0.00374)
fold 1: threshold chosen on inner scenes 0.7 (inner realized -0.00498)
fold 2: threshold chosen on inner scenes 0.98 (inner realized -0.00380)
fold 3: threshold chosen on inner scenes 0.98 (inner realized -0.00836)
fold 4: threshold chosen on inner scenes 0.8 (inner realized -0.00663)

candidates 177783, overlapping front / side 2905 (1.63%); out-of-fold AUC 0.818
Q3 overlaps 154 decisions, avoidable 71

| value function | stage 1 | changed | overlaps total | avoided of avoidable | new overlaps | new corridor exits | realized cost vs Q3 ± SE |
|---|---|---|---|---|---|---|---|
| B_R3 | none | 21.1% | 177 | 10 of 71 | 33 | 6 | -0.00493 ± 0.00091 |
| B_R3 | collision head (threshold from inner scenes) | 19.1% | 169 | 8 of 71 | 23 | 2 | -0.00490 ± 0.00080 |
| B_R3 | perfect filter (upper bound) | 20.8% | 144 | 11 of 71 | 1 | 4 | -0.00650 ± 0.00085 |
| BHxd_R3 | none | 18.0% | 153 | 19 of 71 | 18 | 5 | -0.00434 ± 0.00079 |
| BHxd_R3 | collision head (threshold from inner scenes) | 16.4% | 149 | 15 of 71 | 10 | 0 | -0.00466 ± 0.00071 |
| BHxd_R3 | perfect filter (upper bound) | 17.8% | 137 | 20 of 71 | 3 | 4 | -0.00518 ± 0.00076 |
