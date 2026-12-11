# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs T1, 0.4x7 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); ResNet18 layer4 91 cells x 512; 12 epochs; cuda)

## rear (camera_rear_left_70fov, camera_rear_right_70fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 41588 frames in 29 s (3.6 GiB on cuda)
all sequence ends: vehicle within 30 m 25.9% (4021), fast 486, slow 871
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.953 | 0.748 | 0.553 | 0.588 | -1.263 | -0.083 | nan |
| T1 train (in-fold) | 0.995 | 0.995 | 0.972 | 0.957 | -0.056 | 0.400 | nan |
| 0.4x7 | 0.948 | 0.718 | 0.610 | 0.616 | -1.489 | -0.048 | nan |
| 0.4x7 train (in-fold) | 0.999 | 0.999 | 0.995 | 0.984 | 0.045 | 0.540 | nan |
decision times: vehicle within 30 m 25.5% (1134), fast 141, slow 246
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.945 | 0.751 | 0.547 | 0.568 | -1.315 | -0.087 | nan |
| T1 train (in-fold) | 0.994 | 0.996 | 0.966 | 0.949 | -0.135 | 0.362 | nan |
| 0.4x7 | 0.940 | 0.722 | 0.578 | 0.608 | -1.507 | -0.034 | nan |
| 0.4x7 train (in-fold) | 0.998 | 0.999 | 0.993 | 0.980 | -0.041 | 0.482 | nan |
