# Perfect collision filter (open loop upper bound for a 'collision head' stage before the value function), g2, B_R3 picks

Q3 overlaps within 3.2 s: 154 decisions; avoidable (some deployed candidate has none): 71

| stage-1 filter | changed | overlaps total | avoided of the avoidable | new overlaps (Q3 had none) | realized vs Q3 ± SE |
|---|---|---|---|---|---|
| none (vfg2b) | 21.1% | 177 | 10 of 71 | 33 | -0.00493 ± 0.00091 |
| perfect: no front / side overlap | 20.8% | 144 | 11 of 71 | 1 | -0.00650 ± 0.00085 |
| perfect: no overlap of any kind | 20.6% | 143 | 11 of 71 | 0 | -0.00646 ± 0.00085 |

Note: a perfect filter keeps Q3 even when Q3 overlaps (the value function then has to find the escape); the 'avoided' column needs the value function to pick a non-overlapping candidate.
