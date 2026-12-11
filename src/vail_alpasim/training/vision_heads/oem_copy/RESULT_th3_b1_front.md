# Time-aware heads v3 (/data/b1; 185300 frames, 365 drives; configs T1, 0.4x7, 0.2x13 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]]); ResNet18 layer3 350 cells x 256; all 12 epochs; dropout 0.1, weight decay 0.01; cuda)

## front (camera_front_wide_120fov): 30109 sequences (4207 at decisions), 362 scenes; encoded 36889 frames in 32 s (6.2 GiB on cuda)
T1: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.4x7: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.2x13: epochs kept per fold (early stopping) [12, 12, 12, 12]
all sequence ends: vehicle within 30 m 35.1% (10577), fast 1616, slow 3396, lead moving 7534 of 10577
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.969 | 0.668 | 0.749 | 0.546 | -2.719 | -0.125 | 0.800 |
| T1 train (in-fold) | 0.997 | 0.994 | 0.993 | 0.942 | -0.141 | 0.578 | 0.982 |
| 0.4x7 | 0.968 | 0.763 | 0.880 | 0.742 | -1.795 | 0.030 | 0.816 |
| 0.4x7 train (in-fold) | 0.997 | 0.995 | 0.997 | 0.976 | 0.136 | 0.669 | 0.989 |
| 0.2x13 | 0.960 | 0.760 | 0.872 | 0.748 | -3.871 | 0.047 | 0.827 |
| 0.2x13 train (in-fold) | 0.997 | 0.994 | 0.996 | 0.981 | -0.165 | 0.651 | 0.986 |
decision times: vehicle within 30 m 34.0% (1430), fast 236, slow 446, lead moving 1023 of 1430
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.969 | 0.659 | 0.738 | 0.553 | -2.914 | -0.097 | 0.802 |
| T1 train (in-fold) | 0.998 | 0.992 | 0.988 | 0.917 | -0.155 | 0.543 | 0.983 |
| 0.4x7 | 0.967 | 0.768 | 0.877 | 0.744 | -1.936 | 0.044 | 0.817 |
| 0.4x7 train (in-fold) | 0.998 | 0.994 | 0.997 | 0.969 | 0.363 | 0.712 | 0.986 |
| 0.2x13 | 0.959 | 0.764 | 0.868 | 0.755 | -4.168 | 0.090 | 0.829 |
| 0.2x13 train (in-fold) | 0.997 | 0.990 | 0.992 | 0.971 | -0.044 | 0.660 | 0.983 |
