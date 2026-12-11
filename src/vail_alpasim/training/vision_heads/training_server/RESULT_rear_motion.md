# Rear-camera vector: latest frame vs + motion (w05 decisions, screening; ResNet18 layer4 2 x 3 grid, frames 0.1 s apart)
4620 decisions; follower within 15 m 16.8%, closing follower 5.1%

## 1. Probe (5-fold by scene, linear, PCA 32)
| features | AUC follower < 15 m | AUC closing follower | R^2 rear gap |
|---|---|---|---|
| latest frame (deployed) | 0.906 | 0.707 | 0.438 |
| latest + change over 0.3 s | 0.900 | 0.711 | 0.421 |
| mean of 4 frames | 0.914 | 0.704 | 0.453 |

## 2. Value function (w05 labels before the 16:31 cost fix, default 0.5|0.5, 5 seeds; realized cost change ± SE, share changed)
| rear vector | margin 0.005 | margin 0.01 | margin 0.02 |
|---|---|---|---|
| latest frame (deployed) | -0.0011 ± 0.0007 (55%) | -0.0007 ± 0.0006 (31%) | -0.0003 ± 0.0005 (12%) |
| mean of 4 frames | -0.0018 ± 0.0007 (57%) | -0.0011 ± 0.0006 (31%) | -0.0001 ± 0.0004 (11%) |
