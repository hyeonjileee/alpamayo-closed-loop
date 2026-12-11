# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs T1, 0.4x7 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); ResNet18 layer3 350 cells x 256; 12 epochs; cuda)

## rear (camera_rear_left_70fov, camera_rear_right_70fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 41588 frames in 33 s (6.9 GiB on cuda)
all sequence ends: vehicle within 30 m 25.9% (4021), fast 486, slow 871
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.959 | 0.822 | 0.614 | 0.629 | -0.968 | -0.018 | nan |
| T1 train (in-fold) | 0.996 | 0.996 | 0.963 | 0.918 | 0.128 | 0.393 | nan |
| 0.4x7 | 0.961 | 0.822 | 0.709 | 0.746 | -1.287 | 0.090 | nan |
| 0.4x7 train (in-fold) | 0.997 | 0.997 | 0.980 | 0.968 | 0.072 | 0.503 | nan |
decision times: vehicle within 30 m 25.5% (1134), fast 141, slow 246
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.953 | 0.826 | 0.592 | 0.628 | -1.008 | 0.011 | nan |
| T1 train (in-fold) | 0.997 | 0.994 | 0.963 | 0.907 | 0.079 | 0.371 | nan |
| 0.4x7 | 0.956 | 0.844 | 0.687 | 0.737 | -1.214 | 0.126 | nan |
| 0.4x7 train (in-fold) | 0.996 | 0.998 | 0.978 | 0.957 | 0.052 | 0.489 | nan |
