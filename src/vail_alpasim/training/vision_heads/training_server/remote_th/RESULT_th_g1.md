# Time-aware rear / front heads (/data/gcol; 4838 decisions; rear sequences 4453, front 4453; frames 0.4 s apart, 2.4 s)
60354 frames loaded (14.8 GiB as uint8 224 x 392)

## resnet18: 11.2 M parameters, feature 3072 per image; fp16 2-image batch: VRAM peak 35 MiB, 1.0 ms
| group | head | AUC near | AUC closing | R^2 gap | R^2 closing speed | AUC lead moving |
|---|---|---|---|---|---|---|
| rear | M0 latest | 0.939 | 0.830 | 0.521 | -0.041 | nan |
| rear | M1 concat (no times) | 0.929 | 0.768 | 0.519 | -0.031 | nan |
| rear | M2 per-frame gap + slope | 0.914 | 0.675 | 0.471 | -0.702 | nan |
| rear | M3 time-aware transformer | 0.896 | 0.646 | 0.485 | -0.193 | nan |
| front | M0 latest | 0.894 | 0.626 | 0.403 | 0.049 | 0.896 |
| front | M1 concat (no times) | 0.903 | 0.649 | 0.430 | 0.119 | 0.905 |
| front | M2 per-frame gap + slope | 0.888 | 0.643 | 0.409 | -1.630 | 0.780 |
| front | M3 time-aware transformer | 0.872 | 0.591 | 0.390 | 0.002 | 0.882 |

## convnext_tiny: 27.8 M parameters, feature 4608 per image; fp16 2-image batch: VRAM peak 91 MiB, 1.8 ms
| group | head | AUC near | AUC closing | R^2 gap | R^2 closing speed | AUC lead moving |
|---|---|---|---|---|---|---|
| rear | M0 latest | 0.945 | 0.803 | 0.543 | -0.046 | nan |
| rear | M1 concat (no times) | 0.939 | 0.778 | 0.413 | -0.011 | nan |
| rear | M2 per-frame gap + slope | 0.931 | 0.742 | 0.533 | -0.733 | nan |
| rear | M3 time-aware transformer | 0.899 | 0.612 | 0.519 | -0.320 | nan |
| front | M0 latest | 0.921 | 0.655 | 0.522 | 0.112 | 0.895 |
| front | M1 concat (no times) | 0.918 | 0.639 | 0.496 | 0.178 | 0.903 |
| front | M2 per-frame gap + slope | 0.925 | 0.662 | 0.507 | -1.227 | 0.829 |
| front | M3 time-aware transformer | 0.907 | 0.563 | 0.487 | 0.004 | 0.891 |
