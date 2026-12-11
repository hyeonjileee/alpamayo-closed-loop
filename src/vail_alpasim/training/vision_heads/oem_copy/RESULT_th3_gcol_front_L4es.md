# Time-aware heads v3 (/data/gcol; 63021 frames, 372 drives; configs T1, 0.4x7 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]]); ResNet18 layer4 91 cells x 512; early stopping on 15 % held-out training scenes (cap 30 epochs, patience 3); dropout 0.2, weight decay 0.05; cuda)

## front (camera_front_wide_120fov): 15514 sequences (4453 at decisions), 370 scenes; encoded 20794 frames in 18 s (1.8 GiB on cuda)
T1: epochs kept per fold (early stopping) [7, 1, 1, 3]
0.4x7: epochs kept per fold (early stopping) [2, 1, 1, 2]
all sequence ends: vehicle within 30 m 23.1% (3589), fast 783, slow 897, lead moving 2530 of 3589
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.874 | 0.652 | 0.625 | 0.528 | -9.979 | -0.071 | 0.655 |
| T1 train (in-fold) | 0.951 | 0.821 | 0.776 | 0.668 | -5.941 | 0.114 | 0.818 |
| 0.4x7 | 0.885 | 0.681 | 0.663 | 0.604 | -10.733 | -0.010 | 0.633 |
| 0.4x7 train (in-fold) | 0.943 | 0.765 | 0.727 | 0.676 | -7.328 | 0.025 | 0.775 |
decision times: vehicle within 30 m 22.8% (1014), fast 234, slow 241, lead moving 720 of 1014
| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| T1 | 0.881 | 0.657 | 0.638 | 0.518 | -9.716 | -0.081 | 0.641 |
| T1 train (in-fold) | 0.949 | 0.800 | 0.772 | 0.688 | -6.524 | 0.141 | 0.802 |
| 0.4x7 | 0.889 | 0.673 | 0.665 | 0.601 | -10.785 | -0.014 | 0.619 |
| 0.4x7 train (in-fold) | 0.941 | 0.748 | 0.720 | 0.659 | -8.094 | 0.025 | 0.741 |
