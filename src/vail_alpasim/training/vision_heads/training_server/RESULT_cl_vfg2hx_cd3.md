# hyb_g1s225_gon5e_vfg2hx_cd3_val182 vs gv5e on 181 scenes

mean score 0.8395 vs 0.8599 -> -0.0204 ± 0.0155; passes 157 vs 162
failure reasons, this run: {'offroad': 8, 'left_corridor_laterally': 16} | gv5e: {'offroad': 7, 'left_corridor_laterally': 11, 'collision_at_fault': 1}
picks: {'.': 2205, 'l': 114, 'p': 3, 'g': 14, 't': 1} (switch share 5.6%)

| lk picks in the drive | scenes | score vs gv5e ± SE | lost / won |
|---|---|---|---|
| 0 | 104 | +0.001 ± 0.014 | 1 / 1 |
| 1-2 | 70 | -0.040 ± 0.031 | 4 / 0 |
| 3-4 | 7 | -0.143 ± 0.132 | 1 / 0 |

longest lk run over all drives: 1

LOST:
  0c60eb4c left_corridor_laterally (gv5e pass) score 0.00 vs 1.00  picks ....p...l......
  3dce1d04 left_corridor_laterally (gv5e pass) score 0.00 vs 1.00  picks .l...l.....l....l
  82f67f40 left_corridor_laterally (gv5e pass) score 0.00 vs 1.00  picks ...l...l.....
  a1c1e7d5 left_corridor_laterally (gv5e pass) score 0.00 vs 1.00  picks ............
  bd4383fb left_corridor_laterally (gv5e pass) score 0.00 vs 1.00  picks ..l...l............
  e5c8536c offroad (gv5e pass) score 0.00 vs 1.00  picks ........l.....

WON:
  825dc886 pass (gv5e collision_at_fault) score 1.00 vs 0.00  picks ............
