# Recovery planner (rule-based) — usage

The planner (version **v3p**) that produced the label trajectories in `../labels_r0_v4.npz`, plus the code around it that picks states and filters labels. The code is the same as the version that produced those labels. Only the descriptions, a few comment lines, and the server paths were changed (server paths are left as `<…>` or empty values).

## 1. What it does

From a state where the model, while driving, has left the human path (GT), it computes a 6.4 s trajectory back to the human path. It looks at the map, the logged surrounding cars and the human path.

1. **Default candidate**: rejoin the human path with a 2.5 s 5th-order polynomial curve. Speed follows the speed the human drove at the same place. On curves, lateral acceleration is kept at or below 3 m/s²; the gap to the car ahead is kept with an ACC model. It stops at stop lines, STOP signs, and in logs that end in a stop.
2. **If a check fails, other candidates are tried in a fixed order**: rejoin time 3.0 → 3.5 → 4.0 → 2.0 s, hold for 1 s then rejoin, slow down, yield, wait then go, stop. If all fail, no label is made.
3. **It does not act on reasons the camera cannot see**: it does not speed up to catch up with the human, and it does not stop again at a stop line the human has already left.

The checks are: collision (front, side, rear; margin 0.3 m for cars, 0.5 m for pedestrians), off-road (official rule + 0.3 m margin), corridor (within 3.8 m of the human path), and motion limits (lateral acceleration, deceleration/acceleration, curvature). Finally, the path from actually driving 3.5 s with the official MPC controller is checked once more. Detailed criteria are in the description at the top of `planner.py`; the threshold values are collected in `planner.Params`.

## 2. Files

| File | Role | Step |
|---|---|---|
| `states.py` | Picks the states to label from driving logs and assigns each a band (A–F) | ① |
| `labels.py` | Runs the planner at each chosen state to make the label trajectory | ② |
| `label_qa.py` | Round-trip check: label → model action → trajectory | ③ |
| `nav_conflict.py` | Uses the map lane graph to find intersection labels that turn against the route guidance | ④ |
| `planner.py` | The planner itself. `Teacher` (a planner bound to one driving log) and `Teacher.plan()` | used by ①② |
| `sim.py` | Drives a trajectory with the official AlpaSim controller and vehicle model (the planner's controller check) | shared |
| `rollout_io.py` | Reads closed-loop driving logs and scores trajectories with the official scoring code | shared |
| `oracle.py` | For validation: the planner drives the car itself; checks whether it recovers through to the end of the scene | optional (section 6) |

## 3. Requirements

- Runs in the venv of **AlpaSim** (commit `20235345d7ea9eed5d5156099cf219cd35b2e4dc`). The packages used are `alpasim_utils`, `alpasim_controller`, `alpasim_grpc`, `eval`, plus `shapely`, `scipy`, `omegaconf`, `numpy`, `pandas`. Every step runs on CPU, without a GPU.
- **Closed-loop driving logs**: generate the drives to be labeled yourself with AlpaSim. The following files are read under the AlpaSim output folder (the folder given with `--roots`).

  ```
  <root>/c*/                                              chunk folder = run_dir
    chunk-manifest.json                                   per-scene results (only drives with status pass or fail are used)
    eval-config.yaml                                      scoring config
    controller-config.yaml                                controller config
    controller/alpasim_controller_<rollout_id>.csv        car state per tick (timestamp_us, x, y, vx, wz, acceleration, …)
    rollouts/<scene_id>/<rollout_id>/rollout.asl          driving log (human trajectory, surrounding cars, ego car, driver responses)
  ```

- **Map**: read from the NuRec scene file (`<uuid>.usdz`). Set `SCENES_CSV` at the top of `rollout_io.py` to the path of a CSV with `scene_id` and `usdz` (file path) columns (current value `scenes.csv`).
- **Environment for ③**: needs an environment with `torch` and the Alpamayo 1.5 package (`alpamayo1_5`). Change `ARTIFACT_CFG` at the top of `label_qa.py` to the path of the Alpamayo 1.5 model's `config.json` (the file that contains `action_space_cfg`).

## 4. Steps to make labels

Run every command from this folder with the AlpaSim venv's python (`<AlpaSim venv>/bin/python …`).

**① Pick states**

```bash
python states.py --roots <AlpaSim output folders> --scenes scenes.txt --round r1 --out states.parquet --workers 16
```

- `--scenes`: txt list of scenes to use (one `scene_id` per line). **Include only `train` scenes** (`train` in `../split.json`). Making labels from drives on evaluation scenes contaminates the evaluation.
- `--round`: any tag (the first part of `moment_id` = `<round>|<scene_id>|<t0_us>`).
- If several `--roots` are given, the later folder wins for the same scene (re-runs overwrite).
- One output row = one usable candidate state. Columns include `moment_id`, `round`, `scene_id`, `session_uuid`, `asl`, `run_dir`, `t0_us`, `band`, `d`, `lag`, `psi`, `v`, `v_gt`, `ttf_s`, `is_inf`, `selected`, etc. Band conditions and units are the same as in section 2.3 of `../../README.md`.
- `selected`: states picked from one drive. B–D: up to 16 (the first 2 of each departure first); A and E: up to 4; F: up to 6.
- `is_inf`: whether the driver made a new plan at that tick. CoC text exists only at ticks where the driver planned.
- **Choose the rows to pass to ② yourself.** The shared data used states with `selected == True` and `is_inf == True`. Of those, all B–F (2,482) and a random 1,000 of A were taken, 3,482 in total.

**② Make labels**

```bash
python labels.py --states states.parquet --out labels.parquet --workers 16
```

The input is the output of ①. The required columns are `asl`, `run_dir`, `t0_us`; other columns are passed through unchanged. `t0_us` must be a tick present in `timestamp_us` of the controller CSV.

| Output column | Meaning |
|---|---|
| `ok` | `True` if a label was made |
| `why` | Reason no label was made: `no_csv_row` (that tick is not in the CSV), `map_trap` (a map-error segment where the human drive itself is scored as off-road), `no_candidate:<check>` (every candidate failed that check), `past_stop` (already past a stop line where the human is still stopped), `crawl` (the road ahead is clear but it cannot reach even half the human speed), `error` |
| `cand` | Candidate that passed: `default` (2.5 s rejoin), `T3`, `T3.5`, `T4`, `T2` (rejoin time), `fast<T>` (long rejoin at high speed), `hold1` (hold 1 s, then rejoin), `slow1`, `slow2` (target speed −1 / −2 m/s), `yield<decel>` (yield), `wait<sec>`, `stop` |
| `d0`, `psi0`, `v0` | At the start state: lateral offset (m, + = left of the path), heading difference (rad), speed (m/s) |
| `future_xyz` | Label positions, 64 × 3, flattened into a list. `np.array(x).reshape(64, 3)` |
| `future_rot` | Label orientations, 64 × 3 × 3, flattened into a list. `np.array(x).reshape(64, 3, 3)` |
| `loss_mask` | 64 entries. `False` = an entry after the recorded log ends (a made-up value, since it is outside the log) |
| `lat_acc`, `a_min`, `a_max`, `jerk_max`, `corridor_max` … | Check values of the candidate that passed |

The label format is the same as `../labels_r0_v4.npz`. It covers t0 + 0.1 … 6.4 s, in the car (rig) frame at the t0 state (x = forward, y = left, z = up).

**③ Round-trip check** — three steps

```bash
python label_qa.py prep --labels labels.parquet --out qa_in.npz                       # AlpaSim venv
python label_qa.py rt --inp qa_in.npz --out qa_out.npz                                # torch + alpamayo1_5 environment, CPU
python label_qa.py merge --labels labels.parquet --qa qa_out.npz --out labels_qa.parquet   # AlpaSim venv
```

- The label is converted into actions (acceleration, curvature) with Alpamayo 1.5's `traj_to_action`, then converted back with `action_to_traj`.
- If the converted-back trajectory is off by more than 0.05 m at 1.6 s or 0.15 m at 5 s, that label is dropped. It is also dropped if the normalized action magnitude exceeds max(7.5, human-path curvature ÷ 0.026148 + 1.5). Dropped rows get `ok = False`, `why = "check_d_image"`.
- In v4, 57 of 3,170 were dropped.

**④ Route-guidance judgment**

```bash
python nav_conflict.py --labels labels_qa.parquet --coc <nav folder> --out nav_conflict.parquet --workers 8
```

- Finds labels where the human turned at an intersection in a different direction from the route guidance. Such labels teach a direction that cannot be known from the camera and the guidance text. The judgment uses the map's lane graph. At each fork within the first 4 s of the label (at least 20 m), it looks at the direction of each branch. The following two cases count as a conflict. A road that simply curves is not a conflict.
  - The guidance was straight, but the human turned. This covers cases where the turn was inside an intersection, a straighter branch existed, or every branch was a turn.
  - The human turned the opposite way from the guidance.
- `--coc <nav folder>`: one `<session_uuid>.npz` file per drive. It only needs three arrays. The flag is named `--coc`, but only the route guidance is read.
  - `t0_us` (int64): tick time
  - `nav` (string): the route-guidance text the driver received at that tick
  - `ok` (bool): whether to use this tick
  
  Build them from your own driver logs.
- Drop rows with `nav_conflict == True` in the output. In v4, 175 rows were dropped.
- Known gaps: roundabouts, turns already half done, guidance text that changes for only one tick. 2 straight-through cases at roundabouts were once wrongly flagged.

**⑤ Collect**: the labels are `future_xyz`, `future_rot`, `loss_mask` of rows with `ok == True` and `nav_conflict == False`.

## 5. Calling from Python

```python
import sys; sys.path.insert(0, "planner")
import rollout_io as rio, planner as PL, sim as S, labels as LB

R = rio.load_rollout(asl, run_dir)          # one driving log (map included)
T = PL.Teacher(R)                           # planner bound to this drive. Thresholds are in PL.Params()
row = R.csv[R.csv.timestamp_us == t0].iloc[0]   # car state at that tick
res = T.plan(t0, S.csv_pose(row), float(row.vx), float(row.acceleration),
             yaw_rate=float(row.wz), veh_row=row)    # passing veh_row also runs the controller check
if res.ok:
    xyz, rot = LB.to_label(res.traj, R.ego_rig().interpolate_pose(t0))   # (64, 3), (64, 3, 3), t0 frame
```

- `res`: `ok`, `name` (candidate name), `traj` (65 rig positions, in the driving log's local frame, index 0 = now), `checks` (check results), `tried` (candidates tried).
- `label_rollout()` in `labels.py` adds three filters on top of this (map-error segment, stop line passed, crawling). To get the same labels, use `label_rollout()`.

## 6. Planner validation (`oracle.py`, optional)

If you changed the planner thresholds (`planner.Params`), use this code to confirm that the changed planner still brings the car back. It is not needed to make labels.

```bash
python oracle.py select --roots <AlpaSim output folders> --out oracle_states.parquet --scenes scenes.txt
python oracle.py run --states oracle_states.parquet --out results.parquet --alphas 1.0,0.8,0.5 --workers 24
python oracle.py summary --results results.parquet
python oracle.py check-sim --states oracle_states.parquet --n 20     # confirms the simulator reproduces: re-drives the logged plans
```

- `select`: for each drive, within the scored window, picks as start points the states where the car first gets more than 0.5 / 1 / 2 / 3 m from the human path.
- `run`: from that state, the planner drives the car with the official controller. It replans every 16 ticks, drives to the end of the scene with the logged surrounding cars, and is then judged by the official scoring. `alpha < 1` is the case where only part of the planner's plan is followed (imitating a student that has half learned).
- Our results (244 states): planner failure 0.4 % (1 of 244); share that got back within 0.5 m within 6 s about 89–91 %. From the same states, the original drives failed 36.1 % of the time.

## 7. Differences from the shared labels

`../labels_r0_v4.npz` had two more steps applied after ①–④ of section 4. That code is not included.
- For scenes where a map-error segment appeared even once, all their rows were dropped (11 rows).
- For the route-guidance judgment, rows were dropped using the union of this `nav_conflict.py` and the rules of its previous version. The previous version's code is not included.
