# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs T1, 0.4x7 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); ResNet18 layer4 91 cells x 512; early stopping on 15 % held-out training scenes (cap 30 epochs, patience 3); dropout 0.2, weight decay 0.05; cuda)

## rear (camera_rear_left_70fov, camera_rear_right_70fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 41588 frames in 28 s (3.6 GiB on cuda)
T1: epochs kept per fold (early stopping) [4, 2, 3, 2]
0.4x7: epochs kept per fold (early stopping) [2, 3, 3, 2]
all sequence ends: vehicle within 30 m 25.9% (4021), fast 486, slow 871
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.923 | 0.805 | 0.600 | 0.603 | -1.930 | -0.010 | nan |
| T1 train (in-fold) | 0.976 | 0.969 | 0.830 | 0.774 | -0.819 | 0.169 | nan |
| 0.4x7 | 0.931 | 0.793 | 0.572 | 0.546 | -1.244 | -0.002 | nan |
| 0.4x7 train (in-fold) | 0.978 | 0.975 | 0.846 | 0.752 | -0.495 | 0.185 | nan |
decision times: vehicle within 30 m 25.5% (1134), fast 141, slow 246
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.911 | 0.807 | 0.586 | 0.599 | -2.029 | 0.005 | nan |
| T1 train (in-fold) | 0.976 | 0.968 | 0.824 | 0.786 | -0.744 | 0.168 | nan |
| 0.4x7 | 0.922 | 0.804 | 0.562 | 0.544 | -1.329 | 0.008 | nan |
| 0.4x7 train (in-fold) | 0.974 | 0.981 | 0.835 | 0.774 | -0.456 | 0.199 | nan |
