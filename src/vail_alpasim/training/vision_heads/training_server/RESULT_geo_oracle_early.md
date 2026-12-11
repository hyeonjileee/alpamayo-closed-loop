# Oracle headroom of the geometric candidates (gcol early: 137 G1 225 hyb gv4 drives on training scenes, cost after the 16:31 fix)
1824 decisions of 137 drives; Q3 (k 1) mean cost 0.1047; corridor exits in the window 18, overlaps 25
- best of q3 x 3 k: -0.0121 per decision; + geometric types: -0.0309 (a geometric candidate is the best and beats every q3 k by > 0.01 in 30.5%)

| type | exists | best k vs Q3 k 1 (mean) | better by > 0.01 | worse by > 0.01 | beats every q3 k by > 0.01 | GT lateral (cm) | exits Q3 -> type | overlaps Q3 -> type |
|---|---|---|---|---|---|---|---|---|
| lk | 1280 (70%) | -0.0009 | 53.4% | 21.2% | 42.0% | -19.5 | 15 -> 8 | 22 -> 71 |
| go | 67 (4%) | +0.2801 | 37.3% | 55.2% | 35.8% | -16.4 | 0 -> 0 | 3 -> 22 |
| ts | 1280 (70%) | -0.0046 | 25.3% | 5.8% | 2.4% | -0.9 | 15 -> 11 | 22 -> 18 |

D329 on the lk oracle picks (537): right blocks 67, wrong blocks 78, other (default moved <= 0.5 m or no route) 392
all decisions with the route: default moves > 0.5 m in 34.6%, the human on that stretch in 30.5%

| situation | decisions | best q3 k vs Q3 | + geometric | geometric best by > 0.01 |
|---|---|---|---|---|
| stopped | 67 | -0.0025 | -0.0445 | 50.7% |
| lane | 562 | -0.0137 | -0.0548 | 49.8% |
| turn | 168 | -0.0185 | -0.0759 | 51.8% |
