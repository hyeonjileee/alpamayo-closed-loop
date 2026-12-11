# Early-fusion heads (/data/gcol; 63021 frames, 372 drives; age sets EF0+0.4, EF0+0.8, EF0+0.4+0.8; ResNet18 fine-tuned, conv1 inflated; 6 epochs; cuda)

## rear (camera_rear_left_70fov, camera_rear_right_70fov): 19163 sequences (4838 at decisions), 370 scenes; decoded 42014 frames in 168 s (10.3 GiB uint8 on cuda:0)
all sequence ends: vehicle within 30 m 25.2% (4829), fast 568, slow 1059, approaching 1489 / receding 1914
| model | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| EF0+0.4 | 0.974 | 0.760 | 0.598 | 0.613 | -0.777 | -0.018 | nan |
| EF0+0.4 train (in-fold) | 0.999 | 1.000 | 0.999 | 0.997 | 0.521 | 0.635 | nan |
| EF0+0.8 | 0.972 | 0.734 | 0.655 | 0.590 | -0.892 | -0.056 | nan |
| EF0+0.8 train (in-fold) | 1.000 | 1.000 | 0.999 | 1.000 | 0.530 | 0.667 | nan |
| EF0+0.4+0.8 | 0.978 | 0.714 | 0.624 | 0.635 | -0.752 | 0.018 | nan |
| EF0+0.4+0.8 train (in-fold) | 0.999 | 1.000 | 0.996 | 0.999 | 0.381 | 0.655 | nan |
decision times: vehicle within 30 m 25.5% (1233), fast 151, slow 266, approaching 384 / receding 499
| model | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |
|---|---|---|---|---|---|---|---|
| EF0+0.4 | 0.972 | 0.747 | 0.584 | 0.614 | -0.752 | 0.013 | nan |
| EF0+0.4 train (in-fold) | 1.000 | 0.999 | 0.998 | 0.999 | 0.544 | 0.603 | nan |
| EF0+0.8 | 0.971 | 0.711 | 0.652 | 0.599 | -0.862 | -0.005 | nan |
| EF0+0.8 train (in-fold) | 0.999 | 1.000 | 0.997 | 1.000 | 0.556 | 0.633 | nan |
| EF0+0.4+0.8 | 0.977 | 0.683 | 0.624 | 0.627 | -0.771 | 0.050 | nan |
| EF0+0.4+0.8 train (in-fold) | 1.000 | 1.000 | 1.000 | 1.000 | 0.388 | 0.630 | nan |
