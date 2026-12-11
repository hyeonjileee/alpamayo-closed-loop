# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs T1, 0.4x7 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); convnext_t stage3 336 cells x 384; all 12 epochs; dropout 0.1, weight decay 0.01; cuda)

## rear (camera_rear_left_70fov, camera_rear_right_70fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 41588 frames in 33 s (10.0 GiB on cuda)
T1: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.4x7: epochs kept per fold (early stopping) [12, 12, 12, 12]
all sequence ends: vehicle within 30 m 25.9% (4021), fast 486, slow 871
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.968 | 0.819 | 0.651 | 0.626 | -0.474 | -0.049 | nan |
| T1 train (in-fold) | 0.998 | 0.997 | 0.987 | 0.937 | 0.315 | 0.397 | nan |
| 0.4x7 | 0.960 | 0.827 | 0.677 | 0.711 | -0.914 | 0.089 | nan |
| 0.4x7 train (in-fold) | 0.999 | 0.998 | 0.995 | 0.994 | 0.226 | 0.615 | nan |
decision times: vehicle within 30 m 25.5% (1134), fast 141, slow 246
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.963 | 0.822 | 0.612 | 0.612 | -0.542 | -0.049 | nan |
| T1 train (in-fold) | 0.998 | 0.996 | 0.990 | 0.926 | 0.241 | 0.374 | nan |
| 0.4x7 | 0.954 | 0.826 | 0.637 | 0.720 | -0.980 | 0.145 | nan |
| 0.4x7 train (in-fold) | 0.998 | 0.999 | 0.998 | 0.993 | 0.168 | 0.573 | nan |
