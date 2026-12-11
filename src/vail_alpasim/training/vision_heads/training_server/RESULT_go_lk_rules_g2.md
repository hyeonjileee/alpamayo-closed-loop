# Pick-time rules on the vfg2b_cd0 value function (g2 out-of-fold, no refit)

Realized = expected scene-score loss vs the Q3 plan per decision (lower is better). Paired = rule minus base on the same decisions.

| rule | changed | go picks (under light CoC) | lk k1.05 picks | realized vs Q3 ± SE | paired vs base ± SE | gcol paired | b1 paired | GT vs Q3 (m) |
|---|---|---|---|---|---|---|---|---|
| base (vfg2b_cd0) | 21.1% | 117 (98) | 937 | -0.00493 ± 0.00091 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | -0.0606 |
| R1 no go under red light / yield / crossing CoC | 20.4% | 19 (0) | 963 | -0.00554 ± 0.00085 | -0.00061 ± 0.00033 | -0.00118 ± 0.00056 | +0.00000 ± 0.00035 | -0.0573 |
| R2 no k 1.05 on lk | 18.5% | 117 (98) | 0 | -0.00422 ± 0.00090 | +0.00071 ± 0.00027 | +0.00051 ± 0.00031 | +0.00093 ± 0.00045 | -0.0570 |
| R1 + R2 | 17.7% | 19 (0) | 0 | -0.00487 ± 0.00084 | +0.00006 ± 0.00043 | -0.00076 ± 0.00064 | +0.00094 ± 0.00057 | -0.0536 |
| R3 no k 1.05 at all | 16.0% | 115 (97) | 0 | -0.00417 ± 0.00088 | +0.00076 ± 0.00030 | +0.00063 ± 0.00034 | +0.00090 ± 0.00052 | -0.0564 |
| R1 + R3 | 15.2% | 18 (0) | 0 | -0.00478 ± 0.00082 | +0.00015 ± 0.00045 | -0.00053 ± 0.00065 | +0.00088 ± 0.00062 | -0.0529 |
| R4 oracle: no go behind a stopped lead < 8 m | 21.1% | 107 (98) | 941 | -0.00507 ± 0.00089 | -0.00014 ± 0.00017 | +0.00002 ± 0.00002 | -0.00030 ± 0.00036 | -0.0606 |
| R1 + R2 + R4 oracle | 17.6% | 9 (0) | 0 | -0.00501 ± 0.00082 | -0.00007 ± 0.00046 | -0.00074 ± 0.00064 | +0.00063 ± 0.00067 | -0.0536 |

R1b (driver version, 10-25 07:2x): go vetoed when the CoC matches /\bred\b|traffic light|signal|yield|\bcross|pedestrian/ and not /green|proceed|resume|accelerate|go ahead/ (1020 decisions): go picks 117 -> 22; realized vs Q3 -0.00556 ± 0.00085; paired vs base -0.00063 ± 0.00033 (gcol -0.00119 ± 0.00056, b1 -0.00003 ± 0.00035); changed decisions 1.02%
