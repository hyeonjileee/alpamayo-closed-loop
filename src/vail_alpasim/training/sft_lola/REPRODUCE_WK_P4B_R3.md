# WK · P4b · R3 Reproduction Document

> For team sharing · written 10-19 03:10 (recipe explanation session)
> Only the information needed to rebuild the three models is written here: data, capture points, the models that generated the data, starting models, losses, scenes and lengths, settings, commands, files. Design rationale and the experiment history are in separate documents (`TEAM_WK_SFT_RECIPE.md`, `TEAM_P4B_DAGGER_RECIPE.md`, `<HOME>/jm/SFT/` on the training server) and are not included in this bundle.
> Values were read from each training run's `args.json`, launch scripts, and data summary files.
> Bundle folder: `reproduce_wk_p4b_r3/` = this document + per-scene data path files `scenes/*.csv` + scene lists `scenes/lists/` (Section 5) + code copy `code/` (Section 6). On the training server it is at `<HOME>/reproduce_wk_p4b_r3/`, and the original document is `<HOME>/jm/SFT/REPRODUCE_WK_P4B_R3.md`.

## How to read paths (when viewing on another server)

All paths in the document and the CSVs are **absolute paths on the training server**. If you received the data at another location, just substitute the prefixes below.

| Prefix | Contents | In this bundle |
|---|---|---|
| `<SFT_ROOT>/` | All data: GT-following, closed-loop, and P4b collection rollout logs (`gtfollow_off*`, `closedloop_off*`, `lond_p4b`), scene packs (`packs/off`, `dagger/packs/*`), CoC (`coc`, `dagger/coc/*`), manifests and labels (`manifest.parquet`, `dagger/manifest/*`), trained LoRAs (`runs`, `dagger/runs`), launchers (`dagger/run_*.sh`) | No (shared data) |
| `<NUREC_ROOT>/`, `<NUREC_ROOT>/` | Original NuRec scene `.usdz` files (26.04, 26.01) | No (per-scene path in the CSV's `usdz_nurec_source` column) |
| `<HOME>/jm/SFT/scenes/` | Scene lists (`scenes.csv`, `route_sanity_reject.txt`, `eval441.txt`, `val182.txt`, `lond_902.txt`, `sft/dagger/train1628.txt`) | **Yes** `scenes/lists/` |
| `<HOME>/jm/SFT/sft/`, `collect/`, `deploy/` | Training, data generation, and deployment code (`-v <HOME>/jm/SFT/sft:/work/sft` in the commands) | **Yes** `code/` (copy for checking how it works, Section 6) |
| `<ALPASIM_ROOT>/` | AlpaSim workspace (simulator, Python environment, `.usdz` symlinks) | No |
| `/work/sft` | Where the code is mounted inside Docker (the `sft/` above is mounted here) | — |

- Docker images `jm-a15-b858q3-route:20260923-v1` (training and data generation) and `jm-a15-b858q3-sft:dagger_p4b` (P4b collection rollouts) are local images on the training server. `jm-a15-b858q3-sft:*` is built by adding a LoRA with `deploy/build.sh`.

## 0. At a glance

| | WK (SFT) | P4b (DAgger lateral 1) | R3 (DAgger longitudinal 1, lonr3) |
|---|---|---|---|
| Starting model | Submission model (LoRA 0) | WK | P4b |
| Keep reference (frozen model) | None | WK | P4b |
| Data | SFT rows | SFT rows + DAgger rows (steering recovery) | SFT rows + DAgger rows (longitudinal recovery + on-track) |
| Rollouts that produced the DAgger states | — | Logs of the submission model (before training) driving the training scenes | Logs of P4b driving 902 training scenes |
| Label | Human trajectory | SFT: human / DAgger: recovery planner v3p | SFT: human / recovery: planner v3p / on-track: human trajectory |
| Trained channels | Acceleration + curvature | SFT: both / DAgger: curvature only | Acceleration only (curvature kept at P4b) |
| Draws (updates) | 8,000 (500) | 6,000 (375) | 12,000 (750) |
| GPU · time | 1× RTX 5090 · 4.7 hours | 2 GPUs · 1.8 hours | 2 GPUs · about 3.9 hours |
| Resulting LoRA | `<SFT_ROOT>/runs/v2_WK/lora_final.pt` | `<SFT_ROOT>/dagger/runs/p4b/lora_final.pt` | `<SFT_ROOT>/dagger/runs/lonr3/lora_final.pt` |
| First 16 chars of sha256 | `b60710756e06dca1` | `9b0d843be10a83b3` | `b45a0896800f8b07` |

---

## 1. Common to all three models

### 1.1 Environment

| Item | Value |
|---|---|
| Training and inference image | `jm-a15-b858q3-route:20260923-v1` (submission model = Alpamayo 1.5 W8 + CoC-CFG, Q3 B858) |
| Training code | `<HOME>/jm/SFT/sft/train.py` (WK), `<HOME>/jm/SFT/sft/dagger/train_dagger.py` (P4b, R3). Uses the runtime code inside the image as is |
| Simulator | AlpaSim, same ec2 settings as evaluation. 20 s per scene (0.1 s × 200 ticks), harmonizer off, deterministic |
| closed-loop drive | The first 1.7 s starts on the human trajectory; after that the model drives. A new plan is made every 1.6 s (N = 16) |
| Collector | `<HOME>/jm/SFT/collect/orchestrate.py --mode gtfollow\|closedloop --harmonizer off` (`run_chunk.py`, default `--cache-ticks 16`) |
| Scene table | `<HOME>/jm/SFT/scenes/scenes.csv` (1,923: train 1,723 / val 200). All 56 in `route_sanity_reject.txt` are excluded. The evaluation scenes `eval441.txt` are not in the training pool |

### 1.2 What is trained

- Only the LoRA attached to the action expert is trained. The VLM and Q3 are frozen.
- LoRA: rank 16, alpha 32, 252 Linear layers of the expert (26.06M parameters). LoRA weights are fp32; compute is bf16.

### 1.3 Input and label format

| | Content |
|---|---|
| Input | 4 cameras (left 120°, front wide 120°, right 120°, front tele 30°) × latest 4 frames, ego history over the past 1.6 s, route guidance text (nav), CoC text |
| Label | 64-point trajectory over 6.4 s from that state (0.1 s spacing, t0 body frame) → 64 acceleration/curvature slots via the image's `traj_to_action` |
| Normalization | acceleration ÷ 0.68 m/s², curvature ÷ 0.026 1/m |

### 1.4 Loss `q3_fm` (all three models)

For each state, do the following.
1. With Q3 on, exactly as in deployment, run 10 flow matching steps without gradients and get the w that Q3 picks at each step. Half of the starting noise is seed 42, half is random (`seed42_frac 0.5`).
2. Randomly pick 2 of the 10 steps (`chain_draws 2`).
3. At the picked step's t, set x_t = t × label + (1 − t) × noise, target = label − noise.
4. Mix the directions of the two branches (with CoC / without CoC) using that step's w.
5. Loss = |mixed direction − target|² + 0.25 × ½ × (|branch CoC − target|² + |branch prompt − target|²) (`anchor 0.25`, 0.25 × the mean over the two branches).

- The curvature channel loss is multiplied by clamp((v ÷ 5 m/s)², 1, 25) (`curv_speed_ref 5`, `curv_speed_max 25`). v is the mean speed over the first 1.6 s of the label trajectory (straight-line distance to the 1.6 s point ÷ 1.6; human for SFT rows, planner label for DAgger rows).
- Keep (P4b, R3): at the same input and the same x_t, compute the mixed direction of the frozen reference LoRA and add the squared difference from the model being trained. Channel weighting is the same as in the main loss.
- 5× keep targets (P4b, R3): human 5 s heading change > 15°, or tags `turn`, `gt_lane_change`, or human speed < 1.944 m/s.

### 1.5 Optimization

AdamW (β 0.9 / 0.95, weight decay 0), peak learning rate 2e-4, warmup over the first 3 %, then cosine decay down to 10 % of the peak. Gradient clipping 1.0. 16 samples per update (1 GPU × 16 or 2 GPUs × 8).

### 1.6 Deployment

- `<HOME>/jm/SFT/deploy/build.sh <lora.pt> <tag>` → `jm-a15-b858q3-sft:<tag>`. The driver merges the LoRA into the expert when it loads.
- The base image has `JM_FIXED_CACHE_TICKS=32`. To submit with N = 16, the image ENV must be set to 16. Runtime environment variables are not carried into a submission.

---

## 2. WK (SFT)

### 2.1 How the data was built

| Step | What | Model / tool | Output |
|---|---|---|---|
| ① Recording | **GT following**: move the car exactly along the human trajectory and render 6 cameras every 0.1 s (20 s per scene). The model does not drive | `collect/orchestrate.py --mode gtfollow --harmonizer off` | `<SFT_ROOT>/gtfollow_off`(961) + `<SFT_ROOT>/gtfollow_off_part2`(962) |
| ② Scene packs | JPEGs from 4 cameras, GT trajectory, ego pose as received by the driver, nav text (replay of the driver's route tracker), surrounding objects | `sft/pack_scenes.py` | `<SFT_ROOT>/packs/off/<scene_id>/` (1,874) |
| ③ Select training states | See 2.2 below | `sft/select_states.py`, `sft/map_tags.py` | `<SFT_ROOT>/states_all/states_map.parquet` |
| ④ CoC generation | For each state, reproduce the inference of the **submission model (before training)** exactly and save the CoC text and the pre-training plan (same image cache, route prompt, CoC seed order, Q3, plan conversion). Bit-exact match with driver logs confirmed 6/6 | `sft/gen_coc.py`, image `jm-a15-b858q3-route:20260923-v1` | `<SFT_ROOT>/coc/<scene_id>.npz` |
| ⑤ manifest | Per-state weights, train/val split | `sft/build_manifest.py` | `<SFT_ROOT>/manifest.parquet`, summary `<SFT_ROOT>/manifest.summary.json` |

### 2.2 Capture points (training states)

- Usable states: all 4 cameras have the latest 4 frames, and the past 1.6 s and the future 6.4 s are inside the log.
- The default spacing is 0.5 s.
- Two kinds of places get extra states at 0.2 s spacing (the label is the human trajectory in both).
  1. In each scene, the top 10 % of places where the human's next-3 s speed/heading changes strongly between neighboring states.
  2. Segments where the submission model broke down in its closed-loop diagnostic rollouts (`<SFT_ROOT>/closedloop_off*`). From 3 s before it starts to drift off until failure, up to 6 s.
- Result: train 55,994 states (1,628 scenes), val 6,301 states (182 scenes). Split by scene.

### 2.3 Draw weights (weight in `manifest.parquet`)

- **Wrong**: the pre-training plan differs from the human by any one of: 1.6 s error > 0.5 m, 5 s lateral > 1 m, 3 s longitudinal > 1 m.
- **Weakness type**: each state gets only the first matching type, in the order below.

| Type | Condition |
|---|---|
| L1 | CoC talks about a lane change or swerving around, and on the map the human does not cross into the adjacent lane |
| L6 | Car center is less than 1.5 m from the road boundary |
| L34 | 5 s heading change > 10° |
| C | Approaching or stopping behind a lead vehicle, cut-in |
| L2 | On the map, the human crosses into the adjacent lane |
| L5 | 54 km/h or faster, 5 s heading change < 10° |

- On top of a base that draws every state once, extra draws are added so that "states that are wrong and have a weakness type" make up 52 % of the draws. The target share per type is the ratio of the pre-training model's failure counts on 441.
- The proportions over 5 bins of the label's mean acceleration in the first 1.6 s (< −1.5, −1.5 ~ −0.5, ±0.5, 0.5 ~ 1.5, > 1.5 m/s²) are matched to the val states. `train.py` matches them once more on the train subset.

### 2.4 Training

| Item | Value (`<SFT_ROOT>/runs/v2_WK/args.json`) |
|---|---|
| Start | LoRA 0 (`init_lora null`) |
| Data | `manifest.parquet`, `subset train`, CoC `<SFT_ROOT>/coc` |
| Draws | 8,000 = 16 × 500 updates, weakness weighting + acceleration balancing (`uniform false`) |
| Loss | `q3_fm`, `chain_draws 2`, `anchor 0.25`, `seed42_frac 0.5`, curvature speed weighting 5 / 25 |
| Save | Every 50 updates. **WK = `lora_final.pt` (500)** |

```bash
docker run --rm --gpus device=0 --ipc=host \
  -v <HOME>/jm/SFT/sft:/work/sft:ro -v <SFT_ROOT>:<SFT_ROOT> -w /work/sft \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python jm-a15-b858q3-route:20260923-v1 \
  train.py --manifest <SFT_ROOT>/manifest.parquet --subset train --samples 8000 --batch 16 --lr 2e-4 \
  --rank 16 --objective q3_fm --curv-speed-ref 5 --curv-speed-max 25 --save-every 50 --log-samples \
  --out <SFT_ROOT>/runs/v2_WK
```

---

## 3. P4b (DAgger lateral 1)

### 3.1 Data

| Rows | Source | Count | Draw share |
|---|---|---:|---:|
| SFT rows | Same `manifest.parquet` as WK (same weights) | 55,994 | 50 % |
| DAgger rows | `<SFT_ROOT>/dagger/manifest/mini_r0_v4.parquet` + `.labels.npz` | 2,927 (1,240 scenes) | 50 % |

### 3.2 How the DAgger rows were built

| Step | What | Model / tool | Output |
|---|---|---|---|
| ① Rollouts | Diagnostic logs of the **submission model (before training)** driving the training scenes closed-loop (N = 16, harmonizer off, 20 s, model drives from 1.7 s) | image `jm-a15-b858q3-route:20260923-v1`, `collect/orchestrate.py --mode closedloop` | `<SFT_ROOT>/closedloop_off`, `_off_part2`, and each `_rerun` |
| ② Select states | See 3.3 below | `sft/dagger/states.py --scenes sft/dagger/train1628.txt --round r0` | State table |
| ③ CoC | Read from the logs **the CoC the driver actually produced** at that tick → only planning ticks (every 1.6 s) are used | `sft/dagger/coc_from_rollout.py` | `<SFT_ROOT>/dagger/coc/r0` |
| ④ Labels | Recovery planner **v3p** (3.4) | `sft/dagger/planner.py`, `labels.py`, check `label_qa.py` | labels |
| ⑤ Image packs | Frames of the selected states | `sft/dagger/pack.py` | `<SFT_ROOT>/dagger/packs/r0_v2` |
| ⑥ Exclude route-guidance conflicts | Exclude 175 turn labels where the human turned opposite to the nav guidance, and 11 scenes with map errors | `sft/dagger/nav_conflict.py` | — |
| ⑦ manifest | Band shares and weights (3.5) | `sft/dagger/build_dagger_manifest.py` (version at the time, see 3.5) | `mini_r0_v4.parquet`, `.labels.npz` |

- Count flow: selected states 3,482 → labels generated 3,170 → passed the training-format round-trip check 3,113 → after exclusions 2,927.

### 3.3 Capture points (DAgger states)

- At each tick, project the car's position onto the human path and measure the lateral distance d, the heading error, and the lag.
- Candidate conditions: after the human-driven start segment, before official scoring cuts off, remaining logged path > 0.5 m, remaining logged time ≥ 3.5 s.
- Excluded: heading error > 20°, crawling below 1 m/s while more than 0.3 m off, reversing. Also excluded: states that are more than 1 m off, fully inside another same-direction lane, with no visible reason.

| Band | State | Rows | Draw share |
|---|---|---:|---:|
| A | \|d\| < 0.3 m, \|lag\| < 2 m | 916 | 10 % |
| B | 0.3–1.0 m, moving outward ≥ 0.2 m/s or heading outward | 700 | 20 % |
| C | 1.0–1.5 m | 415 | 20 % |
| D | 1.5–4.0 m | 370 | 30 % |
| E | \|d\| < 0.5 m, more than 5 m behind + more than 1 m/s slower, or closing in fast on a stopped log end | 297 | 10 % |
| F | 1–4 s before failure (takes only slots that are A, E, or no band) | 229 | 10 % |

### 3.4 Label: recovery planner v3p

- Reference line: the human path (smoothed at 0.25 m spacing). Start state: the car's actual position, heading, speed, acceleration, yaw rate (controller log).
- Lateral: a 5th-order polynomial starting from the current curvature merges onto the human path in 2.5 s. At high speed, if the combined acceleration exceeds max(3, human value + 0.5) m/s², a longer merge is used.
- Longitudinal: follow the human speed at the car's current position (curve cap √(3/|κ|), never lowered below the human speed), and keep an IDM + ACC gap to the logged lead vehicle. Stop at stop lines where the human is still stopped, at STOP signs (1 s), and at stopped log ends. Time lag is not caught up.
- Candidate order: default → merge in 3.0 / 3.5 / 4.0 / 2.0 s → hold 1 s, then merge → speed −1, −2 m/s → yield (max decel 1.5 / 2.5 / 4) → wait, then go (2 / 3 / 4.5 s) → stop. The first one that passes is used. If all fail, there is no label.
- Checks (over the full 6.4 s label, within the log, at least 3.5 s)
  - No contact with other vehicles or pedestrians (margin: vehicles 0.3 m, pedestrians/cyclists 0.5 m, being rear-ended included)
  - Official off-road rule + 0.3 m boundary margin
  - Within 3.8 m of the human path
  - |v²κ| ≤ max(4, human + 1) m/s², acceleration in [min(−4, a0), max(1.5, a0)]
  - Drive it for 3.5 s with the official MPC and check again
  - Exclude unjustified crawling
- Format: 64 points in the t0 body frame → the same `traj_to_action` as SFT. The training-format round-trip error is ≤ 0.05 m at 1.6 s and ≤ 0.15 m at 5 s. Slots beyond the end of the log are removed with a loss mask.

### 3.5 DAgger weights (rules at the time of `mini_r0_v4`)

- Within a band: deviation that ended in failure × 2 (but × 1 if less than 1 s before failure), moving outward ≥ 0.2 m/s × 1.5, human ≥ 54 km/h × 1.5.
- Left/right: for each (band × speed bin < 54 / 54–90 / ≥ 90 km/h), left and right weights are made equal (factor 0.5–2).
  - The current `build_dagger_manifest.py` has rules changed later (D137·D139). The code at the time is `<SFT_ROOT>/dagger/oracle/v3/build_dagger_manifest_before_lr_fix.py`; the code hashes are in `<SFT_ROOT>/dagger/code_sha256_data_v4.txt`.
  - To reproduce exactly, use the manifest and labels files above.
- The acceleration bin proportions are balanced by the trainer (`no_dagger_accel_balance false`).

### 3.6 Training

| Item | Value (`<SFT_ROOT>/dagger/runs/p4b/args.json`) |
|---|---|
| Start / keep reference | `<SFT_ROOT>/runs/v2_WK/lora_final.pt` / same file |
| Mix | `dagger_frac 0.5` |
| Loss | SFT rows: `q3_fm` on both channels + keep (weight 1, both channels, ×5 for 5× targets). DAgger rows: `q3_fm` **curvature only** (`dagger_accel_off_bands ABCDEF`), no keep. Curvature speed weighting on all rows (`curv_on all`) |
| Draws | 6,000 = 2 GPUs × 8 × 375 updates. The 3,000 DAgger draws see 1,875 distinct DAgger rows |
| Save | Every 75. **P4b = `lora_final.pt` (375)** |

```bash
docker run --rm --gpus '"device=0,1"' --ipc=host \
  -v <HOME>/jm/SFT/sft:/work/sft:ro -v <SFT_ROOT>:<SFT_ROOT> -w /work/sft \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python jm-a15-b858q3-route:20260923-v1 \
  -m torch.distributed.run --nproc_per_node 2 dagger/train_dagger.py \
  --init-lora <SFT_ROOT>/runs/v2_WK/lora_final.pt --batch 8 --objective q3_fm \
  --curv-speed-ref 5 --curv-speed-max 25 --curv-on all \
  --dagger-manifest <SFT_ROOT>/dagger/manifest/mini_r0_v4.parquet \
  --dagger-labels <SFT_ROOT>/dagger/manifest/mini_r0_v4.labels.npz --dagger-frac 0.5 --samples 6000 \
  --lr 2e-4 --save-every 75 --keep-weight 1.0 --keep-on sft --keep-ref <SFT_ROOT>/runs/v2_WK/lora_final.pt \
  --keep-channels both --keep-boost 5 --keep-boost-heading 15 --keep-boost-speed 1.944 \
  --keep-boost-tags turn,gt_lane_change --dagger-accel-off-bands ABCDEF \
  --out <SFT_ROOT>/dagger/runs/p4b
```

- The submission image `jm-a15-b858q3-sft:p4b-n16-20261013` is this LoRA merged in, with N = 16 set (`jm_driver/experiments/1013_p4b_n16_submission/`).

---

## 4. R3 (DAgger longitudinal 1, lonr3)

### 4.1 Data

| Rows | Source | Count | Draw share (after balancing) |
|---|---|---:|---:|
| Longitudinal recovery rows | States from the P4b collection that are "laterally correct but off only longitudinally" + recovery planner v3p labels | 2,872 (train) + 327 (val, 72 scenes) | 27.2 % |
| On-track rows | States from the P4b collection where "the car is at the human's position" + human trajectory labels (lonB data) | 1,383 (645 scenes) | 22.8 % |
| SFT ordinary rows | From `manifest.parquet`, rows of "slower" events in the human state are set to 0, keeping only ordinary rows | 30,570 (weight > 0) | 50 % |

- Files: `<SFT_ROOT>/dagger/manifest/r3_dag.parquet` + `r3_dag.labels.npz` (recovery + on-track 4,255 rows, 753 scenes), `r3_sft.parquet`, summary `r3.json`, val `r3_valrec.parquet`·`lonb_valdag.parquet`.

### 4.2 How the data was built

| Step | What | Model / tool | Output |
|---|---|---|---|
| ① Rollouts | **P4b** drives 902 training scenes (`scenes/lond_902.txt`) closed-loop with the submission settings (N = 16, Q3, harmonizer off, 20 s, model drives from 1.7 s). 7 batches of 144 | image `jm-a15-b858q3-sft:dagger_p4b` (P4b LoRA merged), `collect/orchestrate.py --mode closedloop`, launcher `<SFT_ROOT>/dagger/run_lond_collect.sh` | raw `<SFT_ROOT>/lond_p4b` |
| ② Measure states | At each new-plan state (every 1.6 s), measure lateral distance, heading, lag, and the plan's 3 s shortfall. 7,931 new-plan states | `sft/dagger/lond_states.py` | `<SFT_ROOT>/dagger/lond/states` |
| ③ CoC, images, nav | The CoC the driver actually produced, frames at that state, route-guidance conflict check | `coc_from_rollout.py`, `pack.py`, `nav_conflict.py` | `<SFT_ROOT>/dagger/coc/lond`, `packs/lond`·`packs/r3`, `lond/nav` |
| ④ Select recovery states | 4.3 | Selected from the `lond_states.py` output | `<SFT_ROOT>/dagger/r3/states_r3.parquet` (3,493) |
| ⑤ Recovery labels | Recovery planner v3p (same planner as 3.4) | `sft/dagger/labels.py` | `<SFT_ROOT>/dagger/r3/labels_r3.parquet` |
| ⑥ manifest | 4.4 | `sft/dagger/build_r3_manifest.py` (usage at the top of the file) | `manifest/r3_*` |

- Recovery label flow: 3,493 → passed 3,401 (dropped: only colliding candidates left 60, unjustified crawling 10, kinematic limits 7, map traps 7, boundary 4, margin 4) → 99 route-guidance conflicts excluded → 103 labels that brake harder than −2.0 m/s² from an ahead state excluded → 3,199.

### 4.3 Capture points

- **Longitudinal recovery rows**: new-plan states from the P4b collection that are laterally correct (\|d\| < 0.5 m, heading error < 5°) but off only longitudinally.
  - Lag 0.5–15 m: 2,920. States beyond 15 m were dropped.
  - Ahead 0.5–5 m: 573. States within 3.5 s of the end of the human path were dropped, per the planner rules.
- **On-track rows**: new-plan states within 0.5 m laterally, lag within ±0.5 m, and speed difference below 1.5 m/s (1,759 on-track).
  - The label is the human's next 6.4 s re-attached to the car's pose at that state.
  - Dropped: 141 where the human moved opposite to the model CoC, and 68 route-guidance conflicts.
  - Kinds: faster 816 · right 296 · slower 271.
- Validation: scenes with crc32(scene_id) % 10 == 0 were held out from both DAgger sources.

### 4.4 Weights

- Recovery row kinds
  - `rec_faster`: d3 > 0.3 m. d3 is the label's 3 s arc length − the executed plan's 3 s progress.
  - `rec_slower`: d3 < −0.3 m.
  - `rec_right`: in between.
  - The weight is clip(\|d3\|, 0.3, 3); for `rec_right` it is 0.3.
- For each speed band (stopped, < 30, 30–54, ≥ 54 km/h), the mean push that the recovery + on-track rows put on the plan is balanced to \|push\| ≤ 0.05 m (`--cap-push 0.05`). The dominant side was scaled down.
  - The "faster" side factors are, in order, 0.539 / 0.232 / 0.121 / 0.168.
  - After balancing, the push is +0.025 m in all bands.
- No single scene exceeds 1 % of the DAgger weight (max 0.63 %).
- Per-row `keep_accel`: if 1, speed is also kept at P4b (595 right·`rec_right` rows, all SFT rows). If 0, speed is learned freely.

### 4.5 Training

| Item | Value (`<SFT_ROOT>/dagger/runs/lonr3/args.json`) |
|---|---|
| Start / keep reference | `<SFT_ROOT>/dagger/runs/p4b/lora_final.pt` / same file |
| Mix | `dagger_frac 0.5` |
| Main loss | All rows `q3_fm` **acceleration channel only** (`main_curv_off`). The trainer's acceleration-bin balancing is off (`no_accel_balance`, `no_dagger_accel_balance`) |
| Keep | All rows (`keep_on all`, `dagger_keep_cols`). The curvature channel is always kept (speed² weighting); the acceleration channel × `keep_accel`. ×5 for 5× targets |
| Draws | 12,000 = 2 GPUs × 8 × 750 updates |
| Save | Every 75. **R3 = `lora_final.pt` (750)** |

```bash
P4B=<SFT_ROOT>/dagger/runs/p4b/lora_final.pt; M=<SFT_ROOT>/dagger/manifest
docker run --rm --gpus '"device=0,1"' --ipc=host \
  -v <HOME>/jm/SFT/sft:/work/sft:ro -v <SFT_ROOT>:<SFT_ROOT> -w /work/sft \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python jm-a15-b858q3-route:20260923-v1 \
  -m torch.distributed.run --nproc_per_node 2 dagger/train_dagger.py \
  --init-lora $P4B --keep-ref $P4B --manifest $M/r3_sft.parquet \
  --dagger-manifest $M/r3_dag.parquet --dagger-labels $M/r3_dag.labels.npz --dagger-frac 0.50 \
  --batch 8 --objective q3_fm --curv-speed-ref 5 --curv-speed-max 25 --curv-on all --lr 2e-4 --save-every 75 \
  --main-curv-off --no-accel-balance --no-dagger-accel-balance --allow-config-mismatch \
  --keep-weight 1.0 --keep-on all --keep-channels both --keep-accel-col keep_accel --keep-boost 5 \
  --keep-boost-heading 15 --keep-boost-speed 1.944 --keep-boost-tags turn,gt_lane_change \
  --dagger-keep-cols --dagger-accel-off-bands H \
  --samples 12000 --out <SFT_ROOT>/dagger/runs/lonr3
```

- All R3 DAgger rows are in band `L`, so `--dagger-accel-off-bands H` applies to no row (the command is kept exactly as in the run log).
- Original launcher: `<SFT_ROOT>/dagger/run_r3.sh`.
- The second arm, lonr3c, uses `manifest/r3c15_*` built with `--cap-push 0.15`; everything else is the same. The chosen checkpoint is `lora_step450.pt`.

---

## 5. Per-scene data path files (`scenes/`)

CSVs that record, for each scene used by the three models, where the original scene file and the processed data are. One line is one scene.

| File | Scenes | What |
|---|---:|---|
| `wk_sft_scenes.csv` | 1,810 (train 1,628 · val 182) | WK's SFT rows. The SFT rows of P4b and R3 use the same scenes |
| `p4b_dagger_scenes.csv` | 1,240 | P4b's DAgger rows (`mini_r0_v4`, 2,927 rows) |
| `r3_scenes.csv` | 902 | P4b collection scenes (`scenes/lond_902.txt`). R3's recovery and on-track rows came from 753 of these scenes |

**Common columns**

| Column | Meaning |
|---|---|
| `scene_id` | AlpaSim scene name (`clipgt-<id>`) |
| `release`, `uuid` | NuRec version (26.01 / 26.04) and scene file name |
| `usdz` | Scene file path in the AlpaSim workspace (a symlink pointing to the location below) |
| `usdz_nurec_source` | Actual scene file location. 26.04 is under `<NUREC_ROOT>/data_2604/…`, 26.01 under `<NUREC_ROOT>/data_2601/…` |

**`wk_sft_scenes.csv`**

| Column | Meaning |
|---|---|
| `split`, `n_moments` | `train` / `val182`, number of training states in that scene (total 62,295) |
| `gtfollow_rollout_asl` | GT-following rollout log the images were captured from (`<SFT_ROOT>/gtfollow_off*`) |
| `pack_dir` | Scene pack used for training (images, ego pose, GT, nav) |
| `coc_npz` | Per-state CoC text and pre-training plan |
| `share_pack_dir` | The same pack in the existing team shared folder (`<SFT_ROOT>/share/SFT/packs`; hard links, so the content is identical) |

**`p4b_dagger_scenes.csv`**

| Column | Meaning |
|---|---|
| `n_rows`, `rows_by_band` | Number of DAgger rows in that scene and count per band (e.g. `A:1 B:2`) |
| `closedloop_rollout_asl`, `session_uuid` | closed-loop rollout log of the pre-training model from which the states were selected (`<SFT_ROOT>/closedloop_off*`) |
| `pack_dir` | Image and history pack (`<SFT_ROOT>/dagger/packs/r0_v2/<session_uuid>`) |
| `coc_npz` | CoC produced by the driver in that rollout (`<SFT_ROOT>/dagger/coc/r0`) |
| `share_pack_dir` | The same pack in the existing team shared folder (`<SFT_ROOT>/share/DAgger/packs`) |

**`r3_scenes.csv`**

| Column | Meaning |
|---|---|
| `heldout_val` | Scene held out for validation (crc32(scene_id) % 10 == 0, 95 scenes) |
| `n_recovery_train`, `n_recovery_val` | Number of longitudinal recovery rows (totals 2,872 / 327) |
| `n_ontrack_train`, `n_ontrack_val` | Number of on-track rows (totals 1,383 / 167) |
| `collection_rollout_asl`, `session_uuid` | P4b collection rollout log (`<SFT_ROOT>/lond_p4b`) |
| `recovery_pack_dir`, `ontrack_pack_dir` | Image pack for recovery rows (`packs/r3`), image pack for on-track rows (`packs/lond`) |
| `coc_npz` | CoC produced by the driver (`<SFT_ROOT>/dagger/coc/lond/b*`) |
| `note` | Filled in for only 9 scenes. For 6, every rollout attempt hit an infrastructure error; for 3, the rollout passed but the scene did not make it into the state table. None of the 9 has training rows. For these scenes, `collection_rollout_asl` lists the attempted logs joined with `;` |

- Per-state (per-row) lists are in each manifest: `<SFT_ROOT>/manifest.parquet`, `<SFT_ROOT>/dagger/manifest/mini_r0_v4.parquet`, `<SFT_ROOT>/dagger/manifest/r3_dag.parquet` (+ `r3_sft.parquet`).
- `scenes/lists/` holds unmodified copies of the original scene lists the document refers to: `scenes.csv` (table of 1,923 scenes), `route_sanity_reject.txt` (56, all excluded), `eval441.txt` (evaluation 441, not used for training), `val182.txt`, `train1628.txt` (training scenes from which the P4b DAgger states were selected), `lond_902.txt` (P4b collection scenes).
- The CSV's `usdz` column is a symlink on the training server. On another server, use the `usdz_nurec_source` column (actual location).
- These files can be regenerated on the training server with `python -I <HOME>/jm/SFT/sft/reproduce_scene_paths.py` (it only reads).

---

## 6. Code copy (`code/`)

A copy for seeing how things work. The code was copied as is from the training server, and paths inside the code refer to the training server ("How to read paths" at the top).

- The model itself is not in this copy. The W8 Alpamayo 1.5 and CoC-CFG Q3 runtimes are inside the Docker image `jm-a15-b858q3-route:20260923-v1` (`/app/jm_fixed32`, `/app/jm_b858q3`).
- The training code loads and uses that runtime as is through `sft/runtime_io.py`. So the training inputs are the same as in real inference.
- The top-of-file description (docstring) of each training file states the rules for that step.

| Step (document section) | Files | What it does |
|---|---|---|
| Collection (1.1, 2.1, 3.2, 4.2) | `collect/orchestrate.py`, `run_chunk.py`, `prefetch.py`, `configs/` | Runs AlpaSim rollouts in batches. `--mode gtfollow` (GT-following recording) / `closedloop` (model drives), `--cache-ticks 16` |
| WK data (2.1–2.3) | `sft/pack_scenes.py` → `sft/select_states.py`, `sft/map_tags.py` → `sft/gen_coc.py` → `sft/build_manifest.py`. The run order is in `sft/chain_coc2.sh` | Scene packs → training states and tags → CoC generation (reproducing the submission model) → manifest (draw weights) |
| Input, model, LoRA (1.2, 1.3) | `sft/runtime_io.py`, `sft/data.py`, `sft/lora.py` | Builds inputs and loads the model with the runtime inside the image. Label trajectory → acceleration/curvature. LoRA |
| WK training (1.4, 2.4) | `sft/train.py` (full `q3_fm` in the top-of-file description), v2 launcher `sft/sft_v2.py`, evaluation `sft/eval_openloop.py` | `q3_fm` training and checkpoint evaluation |
| DAgger states (3.3) | `sft/dagger/states.py`, `rollout_io.py` | Selects band A–F states from closed-loop logs |
| Recovery labels (3.4) | `sft/dagger/planner.py` (recovery planner v3p), `sim.py` (test drive with the official MPC), `labels.py`, `label_qa.py` | Builds and checks label trajectories |
| DAgger inputs (3.2, 4.2) | `sft/dagger/pack.py`, `coc_from_rollout.py`, `nav_conflict.py` | Image packs, driver-produced CoC, route-guidance conflict exclusion |
| P4b manifest (3.5) | `sft/dagger/p4b_manifest_version/build_dagger_manifest_before_lr_fix.py` (version used for P4b), current version `sft/dagger/build_dagger_manifest.py` | Band shares and weights |
| P4b·R3 training (3.6, 4.5) | `sft/dagger/train_dagger.py` (keep and channel options in the top-of-file description) | SFT/DAgger mixing, keep, per-channel loss |
| R3 data (4.2–4.4) | `sft/dagger/lond_states.py` → `labels.py` → `build_r3_manifest.py` (shared functions in `build_lon_manifest.py`, `build_lond_manifest.py`) | Measure planning states in the collection logs → recovery labels → manifest (push 0) |
| Launchers | `runners/run_mini_data_v4.sh` (P4b data), `runners/run_p4.sh` (P4b training, `arm p4b` line), `runners/run_lond_collect.sh` (P4b collection), `runners/r3/r3_data.sh` (R3 data), `runners/run_r3.sh` (R3 training and evaluation) | The order and arguments actually run |
| Deployment (1.6) | `deploy/Dockerfile`, `build.sh`, `overlay/entrypoint.py`, `overlay/lora.py` | Image in which the driver merges the LoRA into the expert when it loads. The LoRA files themselves are `runs/…/lora_final.pt` in the shared data |
| Path files (5) | `sft/reproduce_scene_paths.py` | Builds `scenes/*.csv` |

- The launchers mix in training-server-specific handling such as GPU reservation and queueing. For training arguments, the `args.json` in each training output folder is authoritative (the folder next to the LoRA paths in the Section 0 table).

