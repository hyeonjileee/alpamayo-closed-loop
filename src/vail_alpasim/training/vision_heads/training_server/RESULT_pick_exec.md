# Picks vs the human path (w05, out of fold): 3060 of 4582 decisions with a full 6.4 s human future; cm, change vs the default

| pick | changed | ADE 0.8 | FDE 0.8 | ADE 1.6 | FDE 1.6 | ADE 2.4 | FDE 2.4 | ADE 3.2 | FDE 3.2 |
|---|---|---|---|---|---|---|---|---|---|
| default error (absolute) | — | 432.6 | 465.8 | 471.8 | 547.1 | 513.2 | 634.8 | 556.8 | 729.9 |
| value function, margin 0.005 | 57% | +0.60 | +1.30 | +1.52 | +3.40 | +2.62 | +5.86 | +3.76 | +8.27 |
| value function, margin 0.01 | 30% | -0.11 | -0.12 | -0.08 | +0.02 | +0.05 | +0.55 | +0.28 | +1.38 |
| value function, margin 0.02 | 12% | -0.19 | -0.28 | -0.26 | -0.32 | -0.24 | -0.12 | -0.17 | +0.17 |
| cost oracle (5 pairs x 3 k) | 99% | +1.13 | +2.42 | +2.56 | +5.09 | +3.78 | +6.85 | +4.63 | +7.30 |

Positive = further from the human than the default. The value function trades closeness for lower expected loss where it helps.
