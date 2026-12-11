# Time-aware rear / front heads (/data/gcol; 4838 decisions; rear sequences 4453, front 4453; frames 0.4 s apart, 2.4 s)
60354 frames loaded (14.8 GiB as uint8 224 x 392)

## siglip2_base: 92.9 M parameters, feature 4608 per image; fp16 2-image batch: VRAM peak 199 MiB, 3.2 ms
| group | head | AUC near | AUC closing | R^2 gap | R^2 closing speed | AUC lead moving |
|---|---|---|---|---|---|---|
| rear | M0 latest | 0.909 | 0.769 | 0.438 | -0.163 | nan |
| rear | M1 concat (no times) | 0.908 | 0.754 | 0.299 | -0.025 | nan |
| rear | M2 per-frame gap + slope | 0.879 | 0.721 | 0.425 | -0.705 | nan |
| rear | M3 time-aware transformer | 0.861 | 0.641 | 0.370 | -0.175 | nan |
| front | M0 latest | 0.899 | 0.690 | 0.468 | 0.091 | 0.893 |
| front | M1 concat (no times) | 0.906 | 0.673 | 0.468 | 0.156 | 0.896 |
| front | M2 per-frame gap + slope | 0.897 | 0.675 | 0.464 | -1.010 | 0.847 |
| front | M3 time-aware transformer | 0.891 | 0.656 | 0.448 | 0.061 | 0.891 |
