# G1 checkpoints vs LON-D50 (start), open loop

## Recovery: change of |plan 3 s sideways - target| vs the start model, cm (- = better)

| checkpoint | G1 held-out, B target | G1 held-out, capped label | LON-D50 old lateral held-out |
|---|---|---|---|
| 75 | -2.9 ± 1.4 (n 133, start 71 cm, away 2%) | -3.3 ± 1.3 (n 133, start 73 cm, away 2%) | -2.5 ± 1.4 (n 152, start 114 cm, away 1%) |
| 150 | -11.4 ± 2.9 (n 133, start 71 cm, away 2%) | -11.5 ± 2.8 (n 133, start 73 cm, away 2%) | -11.2 ± 2.6 (n 152, start 114 cm, away 1%) |
| 225 | -4.5 ± 1.9 (n 133, start 71 cm, away 6%) | -5.4 ± 1.7 (n 133, start 73 cm, away 6%) | -6.1 ± 1.7 (n 152, start 114 cm, away 3%) |
| final | -3.0 ± 1.5 (n 133, start 71 cm, away 5%) | -3.3 ± 1.4 (n 133, start 73 cm, away 5%) | -3.7 ± 1.4 (n 152, start 114 cm, away 3%) |

## On-track held-out (the plan should not move)

| checkpoint | |plan 3 s - human| sideways change, cm (+ = worse) | sideways shift by speed band, cm (+ = left) | moved > 0.3 m sideways | 3 s longitudinal shift, cm |
|---|---|---|---|---|
| 75 | -1.0 ± 0.6 (n 357, start 22 cm) | 30-54 -2.9 / 54-72 +1.2 / <30 -0.4 / >=72 +7.9 | 0.8% | -0.0 ± 0.7 |
| 150 | -1.1 ± 0.7 (n 357, start 22 cm) | 30-54 -1.9 / 54-72 +10.5 / <30 -0.3 / >=72 +20.8 | 0.8% | -1.7 ± 0.7 |
| 225 | -0.9 ± 0.6 (n 357, start 22 cm) | 30-54 -5.4 / 54-72 +0.7 / <30 -0.9 / >=72 +4.5 | 1.1% | -0.7 ± 0.6 |
| final | -1.3 ± 0.7 (n 357, start 22 cm) | 30-54 -3.1 / 54-72 +0.8 / <30 -0.7 / >=72 +5.2 | 0.8% | -0.1 ± 0.5 |
