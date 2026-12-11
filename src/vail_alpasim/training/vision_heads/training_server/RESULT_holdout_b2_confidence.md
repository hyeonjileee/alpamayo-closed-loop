# Does the value function carry ANY transferable signal? b2 holdout, picks binned by the predicted gain of the chosen candidate

## B_R3 (vfg2b): candidate-level Spearman(predicted, realized cost change) = +0.171 on 82189 candidates

| predicted gain of the pick | decisions | realized of the pick vs Q3 ± SE | harmful (> +0.005) | helpful (< -0.005) |
|---|---|---|---|---|
| -1 .. -0.05 | 57 | +0.0765 ± 0.0372 | 46% | 32% |
| -0.05 .. -0.03 | 188 | +0.0219 ± 0.0158 | 37% | 36% |
| -0.03 .. -0.02 | 187 | -0.0036 ± 0.0194 | 33% | 45% |
| -0.02 .. -0.01 | 516 | -0.0154 ± 0.0092 | 27% | 47% |
| -0.01 .. -0.005 | 689 | +0.0014 ± 0.0052 | 23% | 34% |
| -0.005 .. 0 | 2991 | -0.0035 ± 0.0014 | 10% | 14% |

## BHxd_R3 (heads input): candidate-level Spearman(predicted, realized cost change) = +0.253 on 82189 candidates

| predicted gain of the pick | decisions | realized of the pick vs Q3 ± SE | harmful (> +0.005) | helpful (< -0.005) |
|---|---|---|---|---|
| -1 .. -0.05 | 5 | +0.5865 ± 0.1995 | 80% | 20% |
| -0.05 .. -0.03 | 84 | +0.0158 ± 0.0344 | 39% | 51% |
| -0.03 .. -0.02 | 126 | +0.0047 ± 0.0237 | 23% | 49% |
| -0.02 .. -0.01 | 287 | -0.0041 ± 0.0113 | 31% | 43% |
| -0.01 .. -0.005 | 614 | -0.0042 ± 0.0059 | 20% | 39% |
| -0.005 .. 0 | 3512 | -0.0027 ± 0.0008 | 8% | 12% |

