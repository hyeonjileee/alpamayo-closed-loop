# Heads and the collision head on the b2 HOLDOUT (never used to train them)

| head | output | b2 decisions | AUC on b2 | (out-of-fold AUC on gcol / b1 for reference) |
|---|---|---|---|---|
| rear | near | 4294 | 0.991 | 0.85-0.88 (key AUC) |
| rear | closing (time to contact) | 4294 | 0.970 | 0.85-0.88 (key AUC) |
| rear | fast vs slow (within 30 m) | 400 | 0.944 | 0.85-0.88 (key AUC) |
| rear | approaching vs receding | 946 | 0.941 | 0.85-0.88 (key AUC) |
| front | near | 4294 | 0.978 | 0.90 (key AUC) |
| front | closing (time to contact) | 4294 | 0.861 | 0.90 (key AUC) |
| front | fast vs slow (within 30 m) | 677 | 0.952 | 0.90 (key AUC) |
| front | approaching vs receding | 905 | 0.894 | 0.90 (key AUC) |
| front | lead moving (within 30 m) | 1429 | 0.901 | 0.90 (key AUC) |
| side_left | occupied (10 m) | 4294 | 0.980 | - |
| side_left | beside (5 m) | 4294 | 0.989 | - |
| side_left | closer vs farther | 1068 | 0.892 | - |
| side_right | occupied (10 m) | 4294 | 0.975 | - |
| side_right | beside (5 m) | 4294 | 0.982 | - |
| side_right | closer vs farther | 1209 | 0.889 | - |
| collision head | front / side overlap of a candidate within 3.2 s | 86817 candidates (2.15% positive) | 0.824 | 0.818 (out-of-fold on g2) |

collision head at the deployed threshold 0.8 on b2: flags 6.69% of candidates, precision 13%, recall 41%
