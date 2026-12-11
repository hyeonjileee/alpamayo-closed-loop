# Value function picking by the GT head only (closeness to the human path) vs cost + GT Pareto (g2 out-of-fold)

| model | rule | margin | changed | lk picks | realized cost vs Q3 ± SE | realized GT change (m) | overlaps total | new overlaps | new corridor exits |
|---|---|---|---|---|---|---|---|---|---|
| B_R3 | Pareto (cost + GT) | 0.01 | 21.1% | 1694 | -0.00493 ± 0.00091 | -0.0606 | 177 | 33 | 6 |
| B_R3 | GT only | 0.05 | 65.2% | 3113 | +0.00862 ± 0.00147 | -0.1060 | 315 | 183 | 20 |
| B_R3 | GT only | 0.1 | 52.9% | 2784 | +0.00694 ± 0.00141 | -0.1034 | 302 | 168 | 18 |
| B_R3 | GT only | 0.2 | 35.7% | 2096 | +0.00495 ± 0.00129 | -0.0940 | 276 | 137 | 15 |
| BHxd_R3 | Pareto (cost + GT) | 0.01 | 18.0% | 1385 | -0.00434 ± 0.00079 | -0.0380 | 153 | 18 | 5 |
| BHxd_R3 | GT only | 0.05 | 61.7% | 3370 | +0.00818 ± 0.00146 | -0.1177 | 291 | 170 | 23 |
| BHxd_R3 | GT only | 0.1 | 47.0% | 2772 | +0.00470 ± 0.00133 | -0.1114 | 265 | 138 | 16 |
| BHxd_R3 | GT only | 0.2 | 29.1% | 1901 | +0.00155 ± 0.00116 | -0.0871 | 236 | 100 | 9 |

## With a PERFECT collision filter first (candidates whose 3.2 s plan overlaps a logged box removed; Q3 always allowed)

| model | rule | margin | changed | realized cost vs Q3 ± SE | GT change (m) | overlaps | new corridor exits | p_partial | p_rear | p_lat |
|---|---|---|---|---|---|---|---|---|---|---|
| B_R3 | Pareto (cost + GT) | 0.01 | 20.6% | -0.00646 ± 0.00085 | -0.0585 | 143 | 4 | -0.0033 | -0.0012 | -0.0044 |
| B_R3 | GT only | 0.1 | 51.1% | -0.00253 ± 0.00112 | -0.0992 | 127 | 15 | +0.0036 | +0.0006 | -0.0046 |
| B_R3 | GT only | 0.2 | 34.3% | -0.00260 ± 0.00103 | -0.0893 | 133 | 12 | +0.0034 | +0.0008 | -0.0047 |
| BHxd_R3 | Pareto (cost + GT) | 0.01 | 17.6% | -0.00516 ± 0.00076 | -0.0377 | 134 | 4 | -0.0038 | -0.0020 | -0.0023 |
| BHxd_R3 | GT only | 0.1 | 45.3% | -0.00425 ± 0.00103 | -0.1084 | 126 | 12 | +0.0036 | +0.0001 | -0.0054 |
| BHxd_R3 | GT only | 0.2 | 27.9% | -0.00475 ± 0.00091 | -0.0851 | 135 | 6 | +0.0032 | +0.0003 | -0.0056 |
