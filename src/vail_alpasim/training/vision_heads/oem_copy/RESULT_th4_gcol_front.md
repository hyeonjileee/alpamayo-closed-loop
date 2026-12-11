# Early-fusion heads (/data/gcol; 63021 frames, 372 drives; age sets EF0+0.4, EF0+0.8, EF0+0.4+0.8; ResNet18 fine-tuned, conv1 inflated; 6 epochs; cuda)

## front (camera_front_wide_120fov): 19163 sequences (4838 at decisions), 370 scenes; decoded 21007 frames in 19 s (5.2 GiB uint8 on cuda:0)
EF0+0.4: epochs kept per fold (early stopping) [1, 2, 2, 1]
EF0+0.8: epochs kept per fold (early stopping) [3, 2, 2, 1]
EF0+0.4+0.8: epochs kept per fold (early stopping) [1, 1, 1, 1]
all sequence ends: vehicle within 30 m 22.6% (4329), fast 1043, slow 1030, approaching 1708 / receding 1337, lead moving 3047 of 4329
| model | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| EF0+0.4 | 0.959 | 0.708 | 0.661 | 0.525 | -5.685 | -0.397 | 0.783 |
| EF0+0.4 train (in-fold) | 0.993 | 0.953 | 0.954 | 0.874 | -2.172 | 0.447 | 0.949 |
| EF0+0.8 | 0.953 | 0.750 | 0.728 | 0.625 | -3.229 | -0.112 | 0.781 |
| EF0+0.8 train (in-fold) | 0.995 | 0.976 | 0.966 | 0.895 | -0.746 | 0.472 | 0.943 |
| EF0+0.4+0.8 | 0.936 | 0.691 | 0.671 | 0.497 | -6.015 | -0.195 | 0.702 |
| EF0+0.4+0.8 train (in-fold) | 0.980 | 0.865 | 0.852 | 0.669 | -3.777 | 0.123 | 0.858 |
decision times: vehicle within 30 m 22.8% (1102), fast 256, slow 262, approaching 427 / receding 338, lead moving 773 of 1102
| model | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| EF0+0.4 | 0.959 | 0.702 | 0.665 | 0.524 | -5.415 | -0.433 | 0.789 |
| EF0+0.4 train (in-fold) | 0.992 | 0.943 | 0.974 | 0.837 | -2.508 | 0.372 | 0.945 |
| EF0+0.8 | 0.956 | 0.744 | 0.719 | 0.614 | -2.985 | -0.171 | 0.787 |
| EF0+0.8 train (in-fold) | 0.994 | 0.978 | 0.976 | 0.879 | -0.960 | 0.427 | 0.943 |
| EF0+0.4+0.8 | 0.936 | 0.692 | 0.687 | 0.489 | -5.953 | -0.190 | 0.700 |
| EF0+0.4+0.8 train (in-fold) | 0.977 | 0.851 | 0.879 | 0.639 | -4.306 | 0.091 | 0.873 |
