# Rear-camera encoder: ResNet18 vs DINOv2-small (w05 decisions)
4620 decisions; follower within 15 m 16.8%, closing follower 5.1%

## 1. Probe (5-fold by scene, linear)
| features (PCA 32) | AUC follower < 15 m | AUC closing follower | R^2 rear gap |
|---|---|---|---|
| ResNet18 2x3 grid | 0.906 | 0.707 | 0.438 |
| DINOv2-small 2x3 grid | 0.889 | 0.654 | 0.393 |
| DINOv2-small CLS | 0.877 | 0.678 | 0.348 |

## 2. Value function (w05, default 0.5|0.5, 5 seeds; realized cost change ± SE, share changed)
| rear encoder | margin 0.005 | margin 0.01 | margin 0.02 |
|---|---|---|---|
| ResNet18 | -0.0021 ± 0.0007 (58%) | -0.0020 ± 0.0006 (31%) | -0.0004 ± 0.0004 (12%) |
| DINOv2-small | -0.0012 ± 0.0008 (57%) | -0.0008 ± 0.0007 (32%) | -0.0004 ± 0.0005 (12%) |
