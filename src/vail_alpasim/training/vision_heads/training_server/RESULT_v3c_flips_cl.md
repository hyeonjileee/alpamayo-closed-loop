# v3c val182 closed loop: lost / gained passes and new off-road failures vs gv5e (rules before the failure)

178 scenes valid in both. v3c lost 4 passes, gained 2; off road in v3c only 2, in gv5e only 0.

## lost pass: 1f3816e3 — v3c offroad (score 0.00), gv5e pass (score 1.00)
- v3c failure metrics first on at: offroad 15.5 s, left_corridor_laterally 16.6 s; drive end 19.9 s. gv5e: left_corridor_laterally 15.5 s, end 19.9 s
- drives separate (> 0.1 m) at 5.2 s; audit rows 16 = fresh plans 16, CoC sha match True
- k != 1 picks (t s: k, rule, forced / learned, speed m/s, Q3 bend rad, nav m, front gap m, states):
  -   4.6: k 0.95, rule 2, forced, v 18.69, bend 0.133, nav 38.0, gap 62.0, [zone,free]
  -   5.2: k 0.95, rule 2, forced, v 17.11, bend 0.1813, nav 28.0, gap 61.9, [zone,free]
  -   8.4: k 0.95, rule 2, forced, v 12.37, bend 0.9274, nav 5.0, gap 61.7, [zone,free]
  -   9.5: k 0.95, rule 2, forced, v 11.17, bend 0.2829, nav None, gap 29.8, [zone,f_appr,f_near]
  -  12.2: k 0.95, rule 2, forced, v 13.36, bend 0.1893, nav 39.0, gap 57.9, [zone,f_appr,free]
  -  13.8: k 0.95, rule 2, forced, v 11.45, bend 0.0077, nav 19.0, gap 62.0, [zone,free]
  -  17.2: k 0.95, rule 3, learned, v 5.07, bend 0.521, nav None, gap 30.3, [f_appr,f_near]  <- after the failure
  -  19.3: k 1.05, rule 5, forced, v 4.08, bend 0.0274, nav None, gap 61.8, [free]  <- after the failure
- last 3 decisions before the failure: 12.2 s k 0.95 rule 2; 13.8 s k 0.95 rule 2; 15.4 s k 1.0 rule 5
- CoC at the last decision before the failure: Turn right into the driveway since the entrance is clear

## lost pass: 957bb1a4 — v3c left_corridor_laterally (score 0.00), gv5e pass (score 1.00)
- v3c failure metrics first on at: left_corridor_laterally 16.3 s; drive end 19.9 s. gv5e: none, end 19.9 s
- drives separate (> 0.1 m) at 4.1 s; audit rows 14 = fresh plans 14, CoC sha match True
- k != 1 picks (t s: k, rule, forced / learned, speed m/s, Q3 bend rad, nav m, front gap m, states):
  -   3.4: k 1.05, rule 5, forced, v 9.06, bend 0.0249, nav None, gap 61.8, [free]
- last 3 decisions before the failure: 12.2 s k 1.0 rule 5; 13.8 s k 1.0 rule 5; 15.4 s k 1.0 rule 5
- CoC at the last decision before the failure: Stop for the red traffic light ahead

## lost pass: e5c8536c — v3c offroad (score 0.00), gv5e pass (score 1.00)
- v3c failure metrics first on at: offroad 18.2 s; drive end 19.9 s. gv5e: none, end 19.9 s
- drives separate (> 0.1 m) at 4.9 s; audit rows 13 = fresh plans 13, CoC sha match True
- k != 1 picks (t s: k, rule, forced / learned, speed m/s, Q3 bend rad, nav m, front gap m, states):
  -   3.3: k 1.05, rule 5, forced, v 0.17, bend 0.0046, nav None, gap 62.4, [free]
  -  11.6: k 1.05, rule 5, forced, v 9.3, bend 0.0346, nav None, gap 61.5, [free]
  -  14.6: k 0.95, rule 2, forced, v 12.03, bend 0.2293, nav None, gap 61.9, [zone,free]
  -  16.2: k 0.95, rule 2, forced, v 11.66, bend 0.2005, nav None, gap 62.0, [zone,free]
- last 3 decisions before the failure: 14.6 s k 0.95 rule 2; 16.2 s k 0.95 rule 2; 17.7 s k 1.0 rule 5
- CoC at the last decision before the failure: Nudge right due to the center divider posts ahead

## lost pass: e9335cc9 — v3c left_corridor_laterally (score 0.00), gv5e pass (score 1.00)
- v3c failure metrics first on at: left_corridor_laterally 18.4 s; drive end 19.9 s. gv5e: none, end 19.9 s
- drives separate (> 0.1 m) at 7.1 s; audit rows 12 = fresh plans 12, CoC sha match True
- k != 1 picks (t s: k, rule, forced / learned, speed m/s, Q3 bend rad, nav m, front gap m, states):
  -   6.4: k 0.95, rule 2, forced, v 10.33, bend 0.0079, nav 40.0, gap 61.0, [zone,free]
  -   7.2: k 1.05, rule 5, forced, v 9.07, bend 0.0093, nav 32.0, gap 61.5, [free]
  -   8.8: k 1.05, rule 5, forced, v 6.82, bend 0.0017, nav 19.0, gap 60.4, [free]
  -  10.4: k 1.05, rule 1, forced, v 3.93, bend 0.0016, nav 11.0, gap 62.1, [r_danger,free]
  -  12.0: k 1.05, rule 5, forced, v 0.92, bend 0.0003, nav 7.0, gap 61.3, [free]
  -  13.6: k 1.05, rule 1, forced, v 0.04, bend 0.0011, nav 7.0, gap 61.0, [r_danger,free]
  -  15.2: k 1.05, rule 1, forced, v 1.45, bend 0.0049, nav 6.0, gap 61.1, [r_danger,free]
  -  16.8: k 1.05, rule 1, forced, v 4.11, bend 0.0125, nav 5.0, gap 60.9, [r_danger,free]
  -  18.4: k 1.05, rule 1, forced, v 6.02, bend 0.0084, nav 5.0, gap 61.8, [r_danger,free]
- last 3 decisions before the failure: 15.2 s k 1.05 rule 1; 16.8 s k 1.05 rule 1; 18.4 s k 1.05 rule 1
- CoC at the last decision before the failure: Nudge to the left to clear the stopped truck blocking the right side of our lane

## gained pass: 825dc886 — v3c pass (score 1.00), gv5e collision_at_fault (score 0.00)
- v3c failure metrics first on at: collision_rear 15.7 s; drive end 20.0 s. gv5e: collision_front 15.9 s, end 20.0 s
- drives separate (> 0.1 m) at 4.2 s; audit rows 12 = fresh plans 12, CoC sha match True
- k != 1 picks (t s: k, rule, forced / learned, speed m/s, Q3 bend rad, nav m, front gap m, states):
  -   3.5: k 1.05, rule 5, forced, v 7.56, bend 0.0051, nav None, gap 56.5, [free]
  -  16.3: k 1.05, rule 1, forced, v 14.1, bend 0.0013, nav None, gap 61.9, [r_danger,free]  <- after the failure
  -  17.9: k 1.05, rule 1, forced, v 15.1, bend 0.0016, nav None, gap 61.6, [r_danger,free]  <- after the failure
  -  19.5: k 1.05, rule 1, forced, v 16.2, bend 0.0037, nav None, gap 61.9, [r_danger,free]  <- after the failure
- last 3 decisions before the failure: 11.5 s k 1.0 rule 3; 13.1 s k 1.0 rule 5; 14.7 s k 1.0 rule 3
- CoC at the last decision before the failure: Nudge right due to a vehicle merging from the left into our lane

## gained pass: d1ba973a — v3c pass (score 1.00), gv5e left_corridor_laterally (score 0.00)
- v3c failure metrics first on at: none; drive end 19.9 s. gv5e: left_corridor_laterally 9.3 s, collision_lateral 10.7 s, collision_rear 10.8 s, end 19.9 s
- drives separate (> 0.1 m) at 7.8 s; audit rows 14 = fresh plans 14, CoC sha match True
- k != 1 picks (t s: k, rule, forced / learned, speed m/s, Q3 bend rad, nav m, front gap m, states):
  -   7.3: k 0.95, rule 2, forced, v 17.71, bend 0.1824, nav 39.0, gap 26.3, [zone,f_appr,f_near]
  -   7.5: k 0.95, rule 2, forced, v 17.66, bend 0.3145, nav 35.0, gap 36.4, [zone]
  -   9.1: k 0.95, rule 2, forced, v 15.2, bend 0.8688, nav 9.0, gap 61.6, [zone,free]
  -  11.6: k 0.95, rule 2, forced, v 12.37, bend 0.4251, nav None, gap 62.0, [zone,free]
  -  14.0: k 0.95, rule 2, forced, v 15.5, bend 0.2087, nav None, gap 58.7, [zone,f_appr,free]
- last 3 decisions before the failure: 15.3 s k 1.0 rule 5; 16.9 s k 1.0 rule 5; 18.5 s k 1.0 rule 5
- CoC at the last decision before the failure: Nudge right due to the centerline post ahead

