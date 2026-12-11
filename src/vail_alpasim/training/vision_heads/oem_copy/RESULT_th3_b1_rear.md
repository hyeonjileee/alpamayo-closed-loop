# Time-aware heads v3 (/data/b1; 185300 frames, 365 drives; configs T1, 0.4x7, 0.2x13 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]]); ResNet18 layer3 350 cells x 256; all 12 epochs; dropout 0.1, weight decay 0.01; cuda)

## rear (camera_rear_left_70fov, camera_rear_right_70fov): 30109 sequences (4207 at decisions), 362 scenes; encoded 73778 frames in 51 s (12.3 GiB on cuda)
T1: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.4x7: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.2x13: epochs kept per fold (early stopping) [12, 12, 12, 12]
all sequence ends: vehicle within 30 m 36.7% (11047), fast 1060, slow 2343
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.975 | 0.685 | 0.610 | 0.534 | -0.019 | -0.088 | nan |
| T1 train (in-fold) | 0.998 | 0.997 | 0.994 | 0.975 | 0.636 | 0.443 | nan |
| 0.4x7 | 0.952 | 0.738 | 0.713 | 0.692 | -0.425 | 0.081 | nan |
| 0.4x7 train (in-fold) | 0.998 | 0.998 | 0.998 | 0.998 | 0.484 | 0.564 | nan |
| 0.2x13 | 0.959 | 0.744 | 0.709 | 0.716 | -0.249 | 0.094 | nan |
| 0.2x13 train (in-fold) | 0.999 | 0.998 | 0.998 | 0.999 | 0.617 | 0.591 | nan |
decision times: vehicle within 30 m 35.3% (1485), fast 144, slow 322
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.973 | 0.690 | 0.604 | 0.544 | -0.088 | -0.058 | nan |
| T1 train (in-fold) | 0.999 | 0.998 | 0.990 | 0.977 | 0.582 | 0.443 | nan |
| 0.4x7 | 0.952 | 0.742 | 0.705 | 0.697 | -0.490 | 0.094 | nan |
| 0.4x7 train (in-fold) | 0.998 | 0.999 | 0.999 | 0.999 | 0.441 | 0.544 | nan |
| 0.2x13 | 0.957 | 0.739 | 0.686 | 0.728 | -0.263 | 0.116 | nan |
| 0.2x13 train (in-fold) | 0.999 | 0.999 | 0.998 | 0.999 | 0.543 | 0.556 | nan |
