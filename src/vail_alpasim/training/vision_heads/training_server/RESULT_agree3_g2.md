# 'Switch only when all three models agree' (g2 out-of-fold; per-seed predictions), Pareto m0.01

| model | rule | stage 1 (collision 0.8 + lk cooldown 3) | changed | lk picks | drives >= 5 lk | realized vs Q3 ± SE | gcol | b1 |
|---|---|---|---|---|---|---|---|---|
| B_R3s | mean (as deployed) | no | 21.8% | 1749 | 165 | -0.00417 ± 0.00094 | -0.00429 | -0.00404 |
| B_R3s | mean (as deployed) | yes | 11.5% | 641 | 0 | -0.00151 ± 0.00054 | -0.00154 | -0.00147 |
| B_R3s | all 3 agree | no | 10.3% | 855 | 60 | -0.00369 ± 0.00076 | -0.00312 | -0.00430 |
| B_R3s | all 3 agree | yes | 4.9% | 330 | 0 | -0.00120 ± 0.00046 | -0.00092 | -0.00149 |
| BHxd_R3s | mean (as deployed) | no | 18.0% | 1385 | 128 | -0.00434 ± 0.00079 | -0.00442 | -0.00425 |
| BHxd_R3s | mean (as deployed) | yes | 9.4% | 525 | 0 | -0.00218 ± 0.00052 | -0.00192 | -0.00245 |
| BHxd_R3s | all 3 agree | no | 10.0% | 758 | 67 | -0.00310 ± 0.00058 | -0.00385 | -0.00229 |
| BHxd_R3s | all 3 agree | yes | 5.5% | 324 | 0 | -0.00135 ± 0.00040 | -0.00179 | -0.00087 |

## Are the switches the three models agree on more often right? (mean-rule picks, no stage 1)

| model | switches | share | realized per switch ± SE | harmful (> +0.005) | helpful (< -0.005) | new corridor exits | new overlaps | lk share |
|---|---|---|---|---|---|---|---|---|
| B_R3s | all 3 agree | 43% | -0.0355 ± 0.0076 | 25% | 57% | 5 | 16 | 89% |
| B_R3s | not all agree | 57% | -0.0070 ± 0.0049 | 27% | 51% | 7 | 22 | 83% |
| B_R3s | (model spread of the picked candidate: agree median 0.0070 vs not 0.0073) | | | | | | | |
| BHxd_R3s | all 3 agree | 53% | -0.0297 ± 0.0059 | 21% | 63% | 2 | 5 | 81% |
| BHxd_R3s | not all agree | 47% | -0.0177 ± 0.0065 | 29% | 51% | 3 | 13 | 83% |
| BHxd_R3s | (model spread of the picked candidate: agree median 0.0038 vs not 0.0047) | | | | | | | |
