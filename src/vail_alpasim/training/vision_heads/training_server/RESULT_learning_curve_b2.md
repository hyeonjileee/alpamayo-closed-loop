# Learning curve on the b2 holdout (4628 decisions; dev = gcol + b1, 9343 decisions in 727 scenes)

Realized cost change vs Q3 per b2 decision (lower is better; Q3 mean cost 0.13). Rules fixed before b2 was looked at.

| inputs | dev share | dev decisions | (a) mean m0.01: changed / realized | (b) all 5 agree | (c) LCB 1 sd | (d) agree + in-distribution |
|---|---|---|---|---|---|---|
| BHx (heads instead of scene / rear) | 25% | 2332 | 21.7% / +0.00211 ± 0.00173 | 10.3% / +0.00150 ± 0.00138 | 13.9% / +0.00195 ± 0.00154 | 2.1% / +0.00056 ± 0.00035 |
| BHx (heads instead of scene / rear) | 50% | 4656 | 26.8% / +0.00457 ± 0.00193 | 11.0% / +0.00276 ± 0.00135 | 14.5% / +0.00296 ± 0.00160 | 1.2% / +0.00034 ± 0.00029 |
| BHx (heads instead of scene / rear) | 100% | 9343 | 10.2% / +0.00082 ± 0.00116 | 3.4% / -0.00008 ± 0.00087 | 5.3% / -0.00029 ± 0.00096 | 0.1% / -0.00007 ± 0.00012 |
| B (scene + rear, as vfg2b) | 25% | 2332 | 19.3% / -0.00224 ± 0.00126 | 8.2% / -0.00238 ± 0.00085 | 11.3% / -0.00207 ± 0.00108 | 6.8% / -0.00201 ± 0.00070 |
| B (scene + rear, as vfg2b) | 50% | 4656 | 18.2% / -0.00282 ± 0.00114 | 6.5% / -0.00124 ± 0.00066 | 9.4% / -0.00158 ± 0.00081 | 5.6% / -0.00073 ± 0.00057 |
| B (scene + rear, as vfg2b) | 100% | 9343 | 16.1% / -0.00248 ± 0.00117 | 4.4% / -0.00024 ± 0.00069 | 7.4% / -0.00088 ± 0.00086 | 4.2% / -0.00049 ± 0.00066 |
