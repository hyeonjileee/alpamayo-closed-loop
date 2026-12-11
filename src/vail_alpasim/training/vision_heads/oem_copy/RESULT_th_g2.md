# Time-aware rear / front heads (/data/gcol; 4838 decisions; rear sequences 4453, front 4453; frames 0.4 s apart, 2.4 s)
60354 frames loaded (14.8 GiB as uint8 224 x 392)

## dinov2_small: 22.1 M parameters, feature 2688 per image; fp16 2-image batch: VRAM peak 61 MiB, 2.6 ms
| group | head | AUC near | AUC closing | R^2 gap | R^2 closing speed | AUC lead moving |
|---|---|---|---|---|---|---|
| rear | M0 latest | 0.930 | 0.820 | 0.463 | 0.003 | nan |
| rear | M1 concat (no times) | 0.928 | 0.767 | 0.483 | -0.013 | nan |
| rear | M2 per-frame gap + slope | 0.905 | 0.730 | 0.453 | -0.527 | nan |
| rear | M3 time-aware transformer | 0.892 | 0.628 | 0.448 | -0.199 | nan |
| front | M0 latest | 0.887 | 0.690 | 0.435 | 0.069 | 0.889 |
| front | M1 concat (no times) | 0.903 | 0.686 | 0.460 | 0.165 | 0.902 |
| front | M2 per-frame gap + slope | 0.894 | 0.641 | 0.478 | -0.977 | 0.860 |
| front | M3 time-aware transformer | 0.890 | 0.662 | 0.440 | 0.096 | 0.892 |

## dinov2_reg_small: 22.1 M parameters, feature 2688 per image; fp16 2-image batch: VRAM peak 69 MiB, 2.3 ms
| group | head | AUC near | AUC closing | R^2 gap | R^2 closing speed | AUC lead moving |
|---|---|---|---|---|---|---|
| rear | M0 latest | 0.925 | 0.801 | 0.522 | 0.024 | nan |
| rear | M1 concat (no times) | 0.926 | 0.778 | 0.505 | -0.015 | nan |
| rear | M2 per-frame gap + slope | 0.912 | 0.737 | 0.478 | -0.569 | nan |
| rear | M3 time-aware transformer | 0.912 | 0.664 | 0.521 | -0.049 | nan |
| front | M0 latest | 0.896 | 0.691 | 0.461 | 0.150 | 0.893 |
| front | M1 concat (no times) | 0.898 | 0.681 | 0.472 | 0.166 | 0.910 |
| front | M2 per-frame gap + slope | 0.888 | 0.650 | 0.447 | -0.873 | 0.850 |
| front | M3 time-aware transformer | 0.888 | 0.665 | 0.414 | 0.097 | 0.884 |
