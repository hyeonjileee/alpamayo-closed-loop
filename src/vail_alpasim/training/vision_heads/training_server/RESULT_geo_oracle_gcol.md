# Oracle headroom of the geometric candidates (gcol: 372 G1 225 hyb gv4 drives on training scenes, cost after the 16:31 fix)
4822 decisions of 370 drives; Q3 (k 1) mean cost 0.1113; corridor exits in the window 83, overlaps 75
- best of q3 x 3 k: -0.0120 per decision; + geometric types: -0.0305 (a geometric candidate is the best and beats every q3 k by > 0.01 in 26.4%)

| type | exists | best k vs Q3 k 1 (mean) | better by > 0.01 | worse by > 0.01 | beats every q3 k by > 0.01 | GT lateral (cm) | exits Q3 -> type | overlaps Q3 -> type |
|---|---|---|---|---|---|---|---|---|
| lk | 3200 (66%) | +0.0066 | 47.6% | 24.0% | 35.7% | -8.6 | 72 -> 62 | 60 -> 197 |
| go | 294 (6%) | +0.1954 | 46.3% | 50.7% | 45.2% | -1.3 | 7 -> 5 | 20 -> 76 |
| ts | 3200 (66%) | -0.0081 | 23.7% | 5.0% | 2.1% | -1.4 | 72 -> 64 | 60 -> 58 |

D329 on the lk oracle picks (1143): right blocks 193, wrong blocks 147, other (default moved <= 0.5 m or no route) 803
all decisions with the route: default moves > 0.5 m in 29.3%, the human on that stretch in 25.7%

| situation | decisions | best q3 k vs Q3 | + geometric | geometric best by > 0.01 |
|---|---|---|---|---|
| stopped | 294 | -0.0035 | -0.0670 | 48.6% |
| lane | 1304 | -0.0150 | -0.0571 | 43.9% |
| turn | 392 | -0.0204 | -0.0743 | 50.5% |
