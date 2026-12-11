# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs 0.4x7 (ages in s: [[0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); ResNet18 layer3 350 cells x 256; all 12 epochs; dropout 0.1, weight decay 0.01; cuda)

## rear (camera_rear_left_70fov, camera_rear_right_70fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 41588 frames in 27 s (6.9 GiB on cuda)
0.4x7: epochs kept per fold (early stopping) [12, 12, 12]
all sequence ends: vehicle within 30 m 25.9% (4021), fast 486, slow 871
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| 0.4x7 | 0.950 | 0.843 | 0.729 | 0.771 | -1.541 | 0.151 | nan |
| 0.4x7 train (in-fold) | 0.998 | 0.998 | 0.950 | 0.923 | -0.150 | 0.458 | nan |
decision times: vehicle within 30 m 25.5% (1134), fast 141, slow 246
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| 0.4x7 | 0.945 | 0.848 | 0.729 | 0.767 | -1.468 | 0.163 | nan |
| 0.4x7 train (in-fold) | 0.998 | 0.999 | 0.946 | 0.909 | -0.190 | 0.437 | nan |

## front (camera_front_wide_120fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 20794 frames in 15 s (3.5 GiB on cuda)
0.4x7: epochs kept per fold (early stopping) [12, 12, 12]
all sequence ends: vehicle within 30 m 23.1% (3589), fast 783, slow 897, lead moving 2530 of 3589
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| 0.4x7 | 0.960 | 0.720 | 0.794 | 0.702 | -4.377 | -0.105 | 0.817 |
| 0.4x7 train (in-fold) | 0.996 | 0.986 | 0.979 | 0.919 | -0.850 | 0.582 | 0.914 |
decision times: vehicle within 30 m 22.8% (1014), fast 234, slow 241, lead moving 720 of 1014
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| 0.4x7 | 0.959 | 0.703 | 0.787 | 0.697 | -4.699 | -0.096 | 0.796 |
| 0.4x7 train (in-fold) | 0.995 | 0.985 | 0.979 | 0.910 | -0.821 | 0.594 | 0.919 |
