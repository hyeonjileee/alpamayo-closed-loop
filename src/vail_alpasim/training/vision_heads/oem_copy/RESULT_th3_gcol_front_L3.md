# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs T1, 0.4x7 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); ResNet18 layer3 350 cells x 256; 12 epochs; cuda)

## front (camera_front_wide_120fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 20794 frames in 24 s (3.5 GiB on cuda)
all sequence ends: vehicle within 30 m 23.1% (3589), fast 783, slow 897, lead moving 2530 of 3589
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.957 | 0.695 | 0.722 | 0.557 | -4.171 | -0.306 | 0.753 |
| T1 train (in-fold) | 0.994 | 0.963 | 0.956 | 0.874 | -1.362 | 0.404 | 0.941 |
| 0.4x7 | 0.954 | 0.732 | 0.835 | 0.768 | -4.076 | 0.093 | 0.798 |
| 0.4x7 train (in-fold) | 0.996 | 0.986 | 0.991 | 0.957 | -0.725 | 0.631 | 0.965 |
decision times: vehicle within 30 m 22.8% (1014), fast 234, slow 241, lead moving 720 of 1014
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.955 | 0.700 | 0.741 | 0.543 | -4.335 | -0.279 | 0.744 |
| T1 train (in-fold) | 0.993 | 0.963 | 0.968 | 0.846 | -1.438 | 0.395 | 0.941 |
| 0.4x7 | 0.954 | 0.720 | 0.833 | 0.763 | -4.363 | 0.078 | 0.776 |
| 0.4x7 train (in-fold) | 0.996 | 0.987 | 0.988 | 0.958 | -0.824 | 0.640 | 0.968 |
