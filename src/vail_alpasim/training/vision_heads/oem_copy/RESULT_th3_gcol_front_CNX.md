# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs T1, 0.4x7 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); convnext_t stage3 336 cells x 384; all 12 epochs; dropout 0.1, weight decay 0.01; cuda)

## front (camera_front_wide_120fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 20794 frames in 22 s (5.0 GiB on cuda)
T1: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.4x7: epochs kept per fold (early stopping) [12, 12, 12, 12]
all sequence ends: vehicle within 30 m 23.1% (3589), fast 783, slow 897, lead moving 2530 of 3589
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.965 | 0.713 | 0.756 | 0.561 | -3.202 | -0.244 | 0.814 |
| T1 train (in-fold) | 0.995 | 0.983 | 0.979 | 0.924 | -0.373 | 0.567 | 0.976 |
| 0.4x7 | 0.963 | 0.732 | 0.842 | 0.766 | -4.269 | 0.090 | 0.840 |
| 0.4x7 train (in-fold) | 0.997 | 0.990 | 0.996 | 0.979 | -0.358 | 0.705 | 0.985 |
decision times: vehicle within 30 m 22.8% (1014), fast 234, slow 241, lead moving 720 of 1014
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.961 | 0.728 | 0.772 | 0.569 | -3.313 | -0.177 | 0.809 |
| T1 train (in-fold) | 0.996 | 0.986 | 0.975 | 0.909 | -0.326 | 0.599 | 0.978 |
| 0.4x7 | 0.958 | 0.733 | 0.850 | 0.748 | -4.592 | 0.101 | 0.833 |
| 0.4x7 train (in-fold) | 0.997 | 0.991 | 0.999 | 0.973 | -0.416 | 0.728 | 0.984 |
