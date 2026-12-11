# Harness as a trust region? (10-27, report discussion; CPU only, existing plans)

1. Drive-level state tail. Same model (LON-D50), same 296 gcol scenes. Guard off = lond_d50 (old nav); guard v1 on = gcol_v1 (hybrid nav).
   - Mean |lat| 0.794 -> 0.745 m (-0.048 ± 0.011).
   - Ticks > 1 m: 26.1 -> 24.2 % (-1.8 ± 0.6 pp).
   - Ticks > 3 m: 3.08 -> 2.67 %.
   - Scenes reaching 3 m: 47 vs 48. Corridor-exit endings: 6 vs 7.
   - Script: state_tail_guard_on_off.py.
2. Pre-cap 3 s push of DAgger rows. G1 (guard on, 1,182 rows) vs R5-C D50 rows (guard off, 1,161 rows, same gcol scenes).
   - Median 0.92 vs 0.99 m; p90 2.52 vs 2.70 m; share > 2 m 18 vs 21 %.
   - Both rounds then cap the push at 1 m.
   - The guard fired at t0 on 238/1,182 G1 rows (20 %). Target B removes the guard's 0.5 m on those rows.
3. Training dose, nominal lr x dagger_frac x steps. Relative to G1 225 (1e-4 x 0.3 x 225):
   - R4-C 300 is 4.4x, R4-B 450 6.7x, R5-C 300/450 4.4/6.7x, B' final 11x.
4. Tail gate (r5_plan/tail_gate.py; valon v6b set; 80 straight on-track moments where the start model leans >= 0.15 m; start = LON-D50 for all rounds).

   | Model | > 0.8 m off at 3 s |
   |---|---|
   | start | 2/80 |
   | G1 75 | 3 |
   | G1 150 | 5 |
   | G1 225 | 3 (PASS) |
   | G1 final | 3 |
   | R5-C 300 / 450 / final | 8 / 7 / 7 |
   | B' 300 / final | 8 / 6 |

   - Mean |3 s err|: start 38.2 cm; G1 225 35.4 (-2.8 ± 0.7 vs start, moves back along the lean); R5-C 300 40.1 (+1.9 ± 1.8).
   - Paired R5-C 300 - G1 225: +4.7 ± 1.6 cm.
   - R5 rounds have only 3–5 extra moments beyond 0.8 m (sign test p 0.06–0.25).
   - Output: gates_g1.txt.

Confounds: G1 differs from R5 in guard-on collection, target B on 20 % of rows, and a ~4–11x smaller dose. Start model, eval set and the 1 m push cap are the same.
