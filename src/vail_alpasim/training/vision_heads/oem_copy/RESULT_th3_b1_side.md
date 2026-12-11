# Time-aware heads v3 (/data/b1; 185300 frames, 365 drives; configs T1, 0.4x7, 0.2x13 (ages in s: [[0.0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]]); ResNet18 layer3 350 cells x 256; all 12 epochs; dropout 0.1, weight decay 0.01; cuda)

## side_left (camera_cross_left_120fov, camera_rear_left_70fov): 30109 sequences (4207 at decisions), 362 scenes; encoded 73778 frames in 50 s (12.3 GiB on cuda)
T1: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.4x7: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.2x13: epochs kept per fold (early stopping) [12, 12, 12, 12]
all sequence ends: occupied (10 m) 20.8% (6277), beside (5 m) 3899, closing from behind 840, getting closer 2933 / farther 3059
| frames | AUC occupied (10 m) | AUC beside (5 m) | AUC closing from behind | AUC closer vs farther | R^2 dx (occupied) | R^2 rel speed (occupied) |
|---|---|---|---|---|---|---|
| T1 | 0.972 | 0.982 | 0.932 | 0.705 | 0.623 | 0.141 |
| T1 train (in-fold) | 0.997 | 0.998 | 0.997 | 0.937 | 0.839 | 0.763 |
| 0.4x7 | 0.976 | 0.986 | 0.958 | 0.866 | 0.623 | 0.590 |
| 0.4x7 train (in-fold) | 0.999 | 1.000 | 0.999 | 0.981 | 0.889 | 0.886 |
| 0.2x13 | 0.975 | 0.981 | 0.962 | 0.886 | 0.649 | 0.695 |
| 0.2x13 train (in-fold) | 0.999 | 0.999 | 1.000 | 0.986 | 0.898 | 0.922 |
decision times: occupied (10 m) 20.3% (855), beside (5 m) 526, closing from behind 116, getting closer 412 / farther 420
| frames | AUC occupied (10 m) | AUC beside (5 m) | AUC closing from behind | AUC closer vs farther | R^2 dx (occupied) | R^2 rel speed (occupied) |
|---|---|---|---|---|---|---|
| T1 | 0.971 | 0.981 | 0.930 | 0.699 | 0.584 | 0.147 |
| T1 train (in-fold) | 0.998 | 0.998 | 0.998 | 0.939 | 0.886 | 0.800 |
| 0.4x7 | 0.975 | 0.985 | 0.957 | 0.866 | 0.599 | 0.614 |
| 0.4x7 train (in-fold) | 0.999 | 1.000 | 1.000 | 0.983 | 0.902 | 0.932 |
| 0.2x13 | 0.973 | 0.979 | 0.959 | 0.886 | 0.608 | 0.702 |
| 0.2x13 train (in-fold) | 0.999 | 0.999 | 1.000 | 0.977 | 0.904 | 0.942 |

## side_right (camera_cross_right_120fov, camera_rear_right_70fov): 30109 sequences (4207 at decisions), 362 scenes; encoded 73778 frames in 45 s (12.3 GiB on cuda)
T1: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.4x7: epochs kept per fold (early stopping) [12, 12, 12, 12]
0.2x13: epochs kept per fold (early stopping) [12, 12, 12, 12]
all sequence ends: occupied (10 m) 23.8% (7175), beside (5 m) 4790, closing from behind 714, getting closer 3629 / farther 3620
| frames | AUC occupied (10 m) | AUC beside (5 m) | AUC closing from behind | AUC closer vs farther | R^2 dx (occupied) | R^2 rel speed (occupied) |
|---|---|---|---|---|---|---|
| T1 | 0.976 | 0.981 | 0.917 | 0.663 | 0.600 | 0.064 |
| T1 train (in-fold) | 0.997 | 0.999 | 0.999 | 0.936 | 0.827 | 0.747 |
| 0.4x7 | 0.980 | 0.986 | 0.961 | 0.861 | 0.549 | 0.664 |
| 0.4x7 train (in-fold) | 0.999 | 1.000 | 0.999 | 0.979 | 0.869 | 0.899 |
| 0.2x13 | 0.976 | 0.984 | 0.970 | 0.861 | 0.545 | 0.678 |
| 0.2x13 train (in-fold) | 0.999 | 0.999 | 0.999 | 0.980 | 0.866 | 0.907 |
decision times: occupied (10 m) 23.0% (966), beside (5 m) 639, closing from behind 100, getting closer 501 / farther 504
| frames | AUC occupied (10 m) | AUC beside (5 m) | AUC closing from behind | AUC closer vs farther | R^2 dx (occupied) | R^2 rel speed (occupied) |
|---|---|---|---|---|---|---|
| T1 | 0.973 | 0.977 | 0.914 | 0.663 | 0.575 | 0.080 |
| T1 train (in-fold) | 0.997 | 0.997 | 0.998 | 0.910 | 0.820 | 0.730 |
| 0.4x7 | 0.978 | 0.985 | 0.950 | 0.857 | 0.537 | 0.668 |
| 0.4x7 train (in-fold) | 0.999 | 0.999 | 0.999 | 0.969 | 0.871 | 0.929 |
| 0.2x13 | 0.974 | 0.983 | 0.964 | 0.851 | 0.524 | 0.707 |
| 0.2x13 train (in-fold) | 0.998 | 0.998 | 1.000 | 0.980 | 0.884 | 0.920 |
