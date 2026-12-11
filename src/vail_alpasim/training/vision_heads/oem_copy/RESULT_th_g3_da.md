# Time-aware rear / front heads (/data/gcol; 4838 decisions; rear sequences 4453, front 4453; frames 0.4 s apart, 2.4 s)
60354 frames loaded (14.8 GiB as uint8 224 x 392)

## depth_anything_v2_small: 24.8 M parameters, feature 2352 per image; fp16 2-image batch: VRAM peak 120 MiB, 5.1 ms
| group | head | AUC near | AUC closing | R^2 gap | R^2 closing speed | AUC lead moving |
|---|---|---|---|---|---|---|
| rear | M0 latest | 0.938 | 0.789 | 0.505 | -0.004 | nan |
| rear | M1 concat (no times) | 0.929 | 0.734 | 0.459 | 0.019 | nan |
| rear | M2 per-frame gap + slope | 0.920 | 0.746 | 0.486 | -0.643 | nan |
| rear | M3 time-aware transformer | 0.901 | 0.670 | 0.444 | -0.035 | nan |
| front | M0 latest | 0.911 | 0.642 | 0.462 | 0.079 | 0.889 |
| front | M1 concat (no times) | 0.919 | 0.675 | 0.506 | 0.119 | 0.905 |
| front | M2 per-frame gap + slope | 0.902 | 0.659 | 0.491 | -0.910 | 0.847 |
| front | M3 time-aware transformer | 0.910 | 0.626 | 0.471 | 0.091 | 0.904 |
