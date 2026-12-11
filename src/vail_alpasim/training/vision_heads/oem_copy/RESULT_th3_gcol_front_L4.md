# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs T1, 0.4x7 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); ResNet18 layer4 91 cells x 512; 12 epochs; cuda)

## front (camera_front_wide_120fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 20794 frames in 23 s (1.8 GiB on cuda)
all sequence ends: vehicle within 30 m 23.1% (3589), fast 783, slow 897, lead moving 2530 of 3589
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.893 | 0.598 | 0.606 | 0.508 | -11.677 | -0.603 | 0.684 |
| T1 train (in-fold) | 0.992 | 0.988 | 0.989 | 0.952 | -2.680 | 0.637 | 0.971 |
| 0.4x7 | 0.911 | 0.646 | 0.711 | 0.650 | -9.400 | -0.233 | 0.745 |
| 0.4x7 train (in-fold) | 0.996 | 0.992 | 0.993 | 0.970 | -1.909 | 0.666 | 0.974 |
decision times: vehicle within 30 m 22.8% (1014), fast 234, slow 241, lead moving 720 of 1014
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.893 | 0.603 | 0.631 | 0.505 | -11.945 | -0.540 | 0.679 |
| T1 train (in-fold) | 0.991 | 0.989 | 0.986 | 0.924 | -2.870 | 0.619 | 0.973 |
| 0.4x7 | 0.913 | 0.639 | 0.715 | 0.635 | -9.674 | -0.227 | 0.746 |
| 0.4x7 train (in-fold) | 0.996 | 0.988 | 0.991 | 0.958 | -1.961 | 0.660 | 0.973 |
