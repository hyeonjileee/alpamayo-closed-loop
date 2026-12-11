# Vision module v1.4 — surrounding vehicles ahead · behind · alongside, lanes, painted lane lines, lead vehicle in the ego's painted lane (for rule-based guards)

Last updated: 10-27 11:4x — **Recommended version v1.4** = v1.3 + **lead vehicle in the ego's painted lane** (`out["painted_lead"]`), `weights/vm_v1.4.pt` (md5 `weights/vm_v1.4.pt.md5`). The 125 outputs of v1.1 and the lane-line outputs of v1.3 are bit-identical in v1.4 (checked on H3 · b2hold). Cost over v1.3 is +4 MiB and +0.6–0.8 ms for the heads. Driver-image smoke: v1.3 (remote) VRAM +42 MiB · inference +3.6 %; v1.4 (official evaluation conditions, local) VRAM +24 MiB · inference +5.1 %, 4 / 4 passed · identical drives (Section 3, 'Cost'). The code (`code/`) must be updated too. The new code still reads v1.3 · v1.2 · v1.1 (`vm_v1.pt`) as is; the previous code is in `code_v1.1/`. Decision log D380 · D382 · D386 · D387

It looks at the 6 cameras only and outputs the following. Every value has a unit, so rule-based guards can use it directly. Regression values also carry an uncertainty width.
- **Nearest vehicle ahead · behind** in our lane and the left/right lanes: gap, speed, closing speed, lateral position, acceleration, movement over the next 1.6 / 3.2 s, whether it is oncoming
- **Ego position within the lane**: how far off the lane center, lane width, distance to the road edge, whether there is an adjacent lane
- **Distance to the stop line**, nearest **pedestrian · cyclist**
- **Lead vehicle in the ego's painted lane** (v1.4): presence · gap of a lead vehicle within 20 m between the ego's left · right lines as seen in the images, and whether the map-based lead vehicle (F0) is inside them
- **Painted lane lines** (v1.2 · v1.3): lateral distance to the left · right lines (at the ego position, 10 m · 20 m ahead), whether each line is visible, the next lines outward, ego offset from the painted lane center · heading · lane width

Compared with the deployed heads (front / rear / front_depart in heads_rt), lead · rear vehicle gaps and closing speeds are much more accurate, and it mistakes an adjacent-lane vehicle for the lead vehicle less often (Section 4 below).

---

## 1. Input

| Item | Details |
|---|---|
| Cameras | `camera_front_wide_120fov`, `camera_front_tele_30fov`, `camera_cross_left_120fov`, `camera_cross_right_120fov`, `camera_rear_left_70fov`, `camera_rear_right_70fov`. The JPEGs exactly as the PAI driver receives them |
| Timestamps | The latest frame and the frames 0.4 · 0.8 · 1.6 · 2.4 s earlier (5 per camera, ±20 ms). A camera without all five frames is treated as missing; if every camera is missing (first 2.4 s after the drive starts), `predict()` returns `None` |
| Ego speed | m/s. Computed from the driver's ego state and passed in. `None` is allowed if unknown, but passing it is more accurate |
| **The telephoto camera is required** | Without the telephoto camera, the lead-vehicle gap gets much worse (10–20 m median error about 1.1 → 2.0 m, Section 4.7). The PAI driver always receives it |

Preprocessing is byte-identical to the deployed heads (1/2 draft decoding → 512×288 → JPEG q88 → 392×224). The encoder is also the same DINOv3 ConvNeXt-T (stage 3), but all of stage 3 was fine-tuned for this module. So **it cannot share the encoder with the deployed heads.**

## 2. Output (all in the `out = vm.predict(...)` dictionary)

### Coordinates and signs
- Reference line = the **center line of the ego lane**, followed along the lane 100 m ahead · 60 m behind. It is not a straight line, so "same lane" is assigned correctly on curved roads too.
- `gap` = along-lane distance between the ego bumper and that vehicle's bumper. Negative means it is alongside.
- `lat` · `lane_offset` · `lat_speed`: **left is +**.
- `closing` = the rate at which the gap shrinks (**+ = getting closer**). Same meaning for lead and rear vehicles.
- Every regression value `x` comes with `x_b` (Laplace width). **`x ± x_b × 1.61` is the 80 % interval** (calibrated on internal validation; actual coverage on H3 is 75–83 % for lead vehicles · 69–78 % for rear vehicles).
- Probabilities (`present`, `oncoming`, `lane_left_exists` …) are 0–1.

### `out["lanes"][slot]` — nearest vehicle ahead · behind, per lane

`slot`: `F0` `R0` (ego lane ahead · behind), `F1` `R1` (adjacent lane on the left), `F-1` `R-1` (adjacent lane on the right), `F2` `R2` `F-2` `R-2` (lanes beyond those)

| Key | Meaning | Unit |
|---|---|---|
| `present` | Probability that a vehicle is in that slot (within 80 m ahead · 50 m behind) | 0–1 |
| `gap`, `gap_b` | Bumper-to-bumper gap | m |
| `lat`, `lat_b` | Distance of that vehicle's center from the ego-lane center line (left +) | m |
| `speed` | That vehicle's speed | m/s |
| `closing` | Closing speed (+ = getting closer) | m/s |
| `lat_speed` | That vehicle's lateral speed (left +). For cut-in detection | m/s |
| `accel` | That vehicle's acceleration | m/s² |
| `move_1p6`, `move_3p2` | Distance that vehicle will travel along the lane over the next 1.6 / 3.2 s | m |
| `oncoming` | Probability that it is an oncoming vehicle. The left lane (`F1` etc.) is often the opposing lane, so always check this too | 0–1 |
| `big` | Probability of a vehicle longer than 7 m (truck · bus) | 0–1 |
| `ttc` | `gap / closing` (when closing > 0.3, otherwise inf) | s |

### `out["ego"]` — ego position within the lane

| Key | Meaning | Unit |
|---|---|---|
| `lane_offset`, `lane_offset_b` | Distance of the ego center from **the line the human usually drove in that scene** (left +). Not the lane center itself (see the correction below) | m |
| `heading_err` | Ego heading relative to the lane direction (left +) | rad |
| `lane_width` | Ego lane width | m |
| `dist_lane_left`, `dist_lane_right` | From the ego center to the left · right lane boundary | m |
| `dist_road_left`, `dist_road_right` | To the road edge (15 = none within 15 m) | m |
| `lane_left_exists`, `lane_right_exists` | Probability that a same-direction adjacent lane exists | 0–1 |
| `oncoming_left` | Probability that the lane immediately to the left is an opposing lane | 0–1 |
| `on_map_lane` | Probability of being on a map lane (low = parking lot · off the map) | 0–1 |

### `out["stop_line"]`, `out["vru"]`
- `stop_line.present`, `stop_line.dist`: stop line (wait line) within 80 m ahead in the ego lane, and its distance from the front bumper
- `vru.present`, `vru.gap`, `vru.lat`, `vru.speed`: nearest pedestrian · cyclist near the travel path (-5…40 m)
- **Traffic-light color is not output** (no label data). Use CoC for red-light decisions.

### `out["painted_lead"]` — lead vehicle in the ego's painted lane (v1.4)

| Key | Meaning |
|---|---|
| `present` | Probability that there is a vehicle whose center is **between the ego's painted left · right lines** and 0–20 m ahead |
| `gap`, `gap_b` | Bumper gap to that vehicle (m) |
| `lat`, `lat_b` | Offset of that vehicle's center from the painted lane center (m, left +) |
| `map_lead_in_lane` | Probability that the map-based lead vehicle `lanes["F0"]` (within 20 m) is inside the ego's painted lane. If low, F0 is likely a vehicle in an adjacent lane (a left-turn lane, etc.) |

- `lanes["F0"]` is the lead vehicle learned from HD-map lanes; `painted_lead` is the lead vehicle seen through the painted lines in the images. If the two disagree (e.g. `F0.present` high but `painted_lead.present` low), suspect a lane mix-up.
- Labels where the lines are not visible out to 20 m (intersections, roads without lines) were left out of training, so trust `painted_lead` less in such places (`lane_lines.left/right.seen` is low).

### `out["lane_lines"]` — painted lane lines (v1.2 · v1.3 · v1.4)

Values seen directly from the painted lines in the front wide camera (not the HD map). Coordinates are relative to the ego bounding-box center, left +, in meters.

| Key | Meaning |
|---|---|
| `left` / `right` | The lines immediately left · right of the ego vehicle. `seen` (probability the line is visible), `lat` (lateral position of the line at the ego position; + for the left line, − for the right line), `lat_10m` · `lat_20m` (lateral position of the line 10 m · 20 m ahead; shows curvature), each with `_b` (uncertainty width) |
| `left2` / `right2` | The next line outward (the outer line of the adjacent lane). `seen`, `lat`, `lat_b` |
| `offset`, `offset_b` | Offset of the ego center from the painted lane center (left +). Learned where both lines are visible and the width is 2.4–4.8 m |
| `heading_err`, `heading_err_b` | Ego heading relative to the painted lane direction (rad, left +) |
| `width`, `width_b` | Painted lane width |

- **Remaining distance to the line** = `left.lat - vehicle_width/2`, `-right.lat - vehicle_width/2`. The ego vehicle width is 2.0–2.16 m depending on the scene.
- If `seen` is low (intersections, roads without lines, night · fog), do not use that line's `lat`.
- `ego.lane_offset` (learned from the map, relative to 'the line the human usually drove') and `lane_lines.offset` (relative to the painted lane center) are different values. For whether the vehicle is leaving its lane, `lane_lines` is much more accurate (4.9).

## 3. Usage

```python
import sys; sys.path.insert(0, "<this folder>/code")
from vm_rt import VisionModule
vm = VisionModule("<this folder>/weights/vm_v1.4.pt",          # v1.3 · v1.2 · v1.1 also load with the same code
                  dinov3_repo="<this folder>/weights/dinov3_repo",
                  dinov3_weights="<this folder>/weights/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth")

# In the driver's submit_image_observation() (where heads_rt.keep() is called):
vm.feed(session_id, request.camera_image.logical_id, request.camera_image.frame_end_us, bytes(request.camera_image.image_bytes))
# At decision time (if possible, call vm.start(session_id) first when the VLM starts writing CoC; JPEG decoding then runs ahead and its time is hidden):
out = vm.predict(session_id, ego_speed_mps)
lead = out["lanes"]["F0"]
if lead["present"] > 0.5 and lead["gap"] - 1.61 * lead["gap_b"] < 5.0: ...
vm.drop(session_id)   # when the session ends
```

- To check on a recorded drive: `python code/vm_example.py --asl <rollout.asl> --ckpt weights/vm_v1.pt` (prints every 0.4 s, saves parquet)
- To tune rules offline: `data/pred_h3.parquet` — module outputs and labels (`true_*`) side by side for 29,164 timestamps of the H3 holdout.

### Checklist for attaching to the driver
1. **What to put in the image**: `vm_spec.py`, `vm_model.py`, `vm_rt.py` from `code/`, and `weights/vm_v1.4.pt` (70 MB; for v1.1, `vm_v1.pt` 60 MB). Weights from v1.2 onward load only with the new code. The DINOv3 repo and weights are already in the fv2c-family driver images (lines 8–9 of `ctx_fv2c/Dockerfile` copy them to `/app/jm_sft/dinov3_repo` and `/app/jm_sft/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth`, and the md5 e2c4f1d3… matches the weights in this folder).
2. **Camera input**: in `submit_image_observation()`, pass all 6 cameras to `vm.feed()`. The current deployed heads do not take the telephoto camera, so do not leave it out.
3. **Pre-decoding**: call `vm.start(sid)` when a decision starts (where `heads_rt.start()` is called now), and call `vm.predict(sid, ego_speed)` at decision time.
4. **Handling None**: for the first 2.4 s after the drive starts, the output is `None`. Make the guard do nothing during that time.
5. **Relation to the deployed heads**: if this module replaces the deployed heads, VRAM stays about the same. Keeping both costs 58 MiB or more extra for weights.
6. **Smoke test required**: after attaching, run a 4-scene smoke the same way as D374, and check that peak VRAM is below 16,384 MiB and how much the median decision time increases.

### Cost — read together with the competition limits (driver VRAM limit 16,384 MiB, inference time)

Measured on an idle GPU, in a separate process, with raw JPEGs (`training/vm_bench.py`, RTX 5090, 20 calls at 1.6 s intervals).

| Item | Default (encoder, 5 images at a time) | 2 at a time |
|---|---|---|
| Weights | 58 MiB | 58 MiB |
| Peak extra allocation during a call | 94 MiB | 78 MiB |
| **Process memory increase** (vs. an empty CUDA context, per nvidia-smi) | **+238 MiB** | +196 MiB |
| GPU time (encoder + decoder) | about 23 ms (idle GPU) | about 2× |
| CPU JPEG decoding | about 45–60 ms → hidden if run ahead with `start()` during VLM generation | same |

- **v1.4**: separate process +248 MiB (v1.3 +244, `reports/bench_v1.4.txt`), heads +0.6–0.8 ms.
- **v1.2 · v1.3 (with lane lines)**: +244 MiB (v1.1 +238 MiB), decoder time +1–3 ms (measured twice on an idle GPU, `reports/bench_v1.2.txt`). The encoder is the same as v1.1.
- **VRAM budget**: the current submission image peaked at 15,968 MiB in the smoke (deployed heads included, D374). Adding the +238 MiB above as is gives about 16,206 MiB, leaving about 180 MiB to the limit.
- **In practice it is likely to be less.** Inside the driver it uses the same PyTorch memory cache as the VLM, so this module's computation reuses cache the VLM has freed. Replacing the deployed heads (an encoder of the same size) with this module keeps it about the same; keeping both definitely adds the 58 MiB of weights.
- **Driver-image smoke (10-27, v1.3, remote 205)**: v1.3 was attached to the same image as the submission image (VAIL-plus). It called `feed` per camera, `start` at CoC start, and `predict` per inference; outputs were only logged and not used for driving. On the same GPU, the same 4 scenes were run one after another with the baseline image without the module.

  | Item | Baseline (same image as submission) | + v1.3 | Difference |
  |---|---|---|---|
  | Driver peak VRAM (nvidia-smi) | 15,968 MiB | **16,010 MiB** | **+42 MiB** (374 MiB left to the 16,384 limit) |
  | Median inference time | 2.928 s | 3.032 s | +3.6 % (+104 ms) |
  | One `predict()` call | — | median 35 ms, p90 46 ms (JPEG decoding hidden by `start()`, 0.1 ms; encoder 28 ms, heads 7 ms) | |
  | Drive | | | 0.0 m difference over 4 scenes × 199 ticks (identical, since the outputs are not used) |
  | Errors | | output on 49 of 53 `predict` calls (None in the first 2.4 s), 0 errors | |

  - Because it shares the PyTorch memory cache with the VLM, the increase (+42 MiB) was much smaller than the +244 MiB measured in a separate process.
  - The first `predict` takes 1.3 s (GPU kernel warm-up). Calling it once before the first decision hides this.
- **Official-evaluation-conditions smoke (10-27 11:22–11:33, v1.4, local)**: read-only root, user 10001, no `JM_*` environment variables, run with the values baked into the image. The baseline image and the image with v1.4 attached were run at the same time on different GPU pairs with the same 4 scenes.

  | Item | Baseline (same image as submission) | + v1.4 | Difference |
  |---|---|---|---|
  | Driver peak VRAM (5 s sampling) | 15,972 MiB | **15,996 MiB** | **+24 MiB** (388 MiB left to the 16,384 limit) |
  | Median / p90 inference time | 2.589 / 3.206 s | 2.721 / 3.362 s | +5.1 % / +4.9 % |
  | One `predict()` call | — | 33–49 ms | |
  | Result · drive | 4 / 4 passed | 4 / 4 passed | 0.0 m difference from the baseline drive (identical, since the outputs are not used) |
  | Output | | 45 of 49 `predict` calls (the first decision of each run is before 2.4 s, so None), 0 errors | |

  - At the same time, a CPU analysis job (nice 19) was running on this server. That may be why the inference increase is slightly larger than in the remote smoke (+3.6 %).
- **After a teammate attaches it the way they will actually use it, run the same smoke once more.** Compare peak VRAM and call time against the baseline the same way as D374; it must not exceed 16,384 MiB.
- **Time**: about 23 ms of GPU time is added to 1 driver decision (median about 2.9 s) (under +1 %). If JPEG decoding is not hidden with `start()`, about 50 ms more is added.

## 4. Accuracy (v1.1 = variant F, epoch 5)

Measured on two holdouts. Neither was ever used for training or checkpoint selection.
- **H3**: 200 scenes, 29,164 timestamps
- **b2hold**: 353 scenes, 40,204 timestamps

"Deployed heads" means the current driver's front / rear / front_depart heads run on the same frames. All labels use this module's lane-based definitions. Full tables are in `reports/METRICS_h3.md`, `reports/METRICS_b2hold.md`.

### 4.1 Ego-lane lead vehicle (`F0`) gap — H3

| True gap | Median error | Within 1 m | Overestimated by > 2 m | 80 % interval coverage | Deployed heads median error |
|---|---|---|---|---|---|
| 0–5 m | 0.47 m | 75 % | 13 % | 75 % | 3.17 m |
| 5–10 m | 0.52 m | 73 % | 7 % | 83 % | 1.88 m |
| 10–15 m | 1.05 m | 47 % | 17 % | 82 % | 2.63 m |
| 15–20 m | 1.26 m | 44 % | 21 % | 81 % | 3.36 m |
| 20–40 m | 1.89 m | 29 % | 27 % | 81 % | 7.74 m |
| 40–80 m | 4.55 m | 13 % | 32 % | 77 % | 9.41 m |

- **Queue** (ego stopped, lead vehicle within 15 m): within 1 m **67 %**, overestimated by > 2 m 13 %. Deployed heads: 15 % / 67 %.
  - On b2hold: within 1 m **84 %**, overestimated 4 % (deployed heads 21 % / 55 %).
  - Error quantiles: 10 % −1.68 m, median −0.23 m, 90 % +3.08 m. There is an occasional tail of large overestimates, so use the lower bound (`gap - 1.61*gap_b`) for departure rules. It is smaller than the true gap with probability 91 %.
- **b2hold lead-vehicle gap median error**: 0.48 / 0.52 / 0.74 / 1.14 / 1.98 / 6.15 m (bins in the same order as the table above).

### 4.2 Ego-lane rear vehicle (`R0`) gap — H3

| True gap | Median error | Within 1 m | Overestimated by > 2 m | 80 % interval coverage | Deployed heads median error |
|---|---|---|---|---|---|
| 0–5 m | 0.51 m | 78 % | 12 % | 74 % | 1.48 m |
| 5–10 m | 0.61 m | 72 % | 6 % | 78 % | 1.74 m |
| 10–20 m | 0.95 m | 52 % | 10 % | 76 % | 2.06 m |
| 20–30 m | 2.16 m | 28 % | 25 % | 69 % | 3.47 m |
| 30–50 m | 3.42 m | 16 % | 24 % | 73 % | 4.95 m |

For rear vehicles, the 80 % interval is slightly narrow on H3 (69–78 %). To be conservative, multiply `gap_b` by 1.2.

### 4.3 Presence and speed — H3

| Slot | Presence AUC | Speed MAE | Closing speed MAE | Deployed heads closing speed MAE | 1.6 s movement MAE | Oncoming AUC |
|---|---|---|---|---|---|---|
| F0 (ego lane, ahead) | 0.951 | 1.06 m/s | 1.03 m/s | 1.79 m/s | 2.0 m | 0.80 |
| R0 (ego lane, behind) | 0.969 | 0.97 | 0.92 | 1.37 | 1.7 | 0.89 |
| F1 / R1 (left lane) | 0.924 / 0.965 | 1.32 / 1.30 | 1.74 / 1.58 | — | 2.6 / 2.4 | 0.97 / 0.99 |
| F-1 / R-1 (right lane) | 0.921 / 0.945 | 0.93 / 0.85 | 0.92 / 0.84 | — | 1.8 / 1.5 | 0.75 / 0.84 |
| ±2 lanes | 0.82–0.89 | 1.4–2.2 | 1.3–3.0 | — | 2.0–3.6 | 0.74–0.94 |

- The values above are errors within 40 m ahead and behind, when a vehicle is actually present.
- Left-lane slots have many oncoming vehicles, so their closing-speed error is large.
- **Without ego speed as input** (measured on v1 variant E, same architecture): lead-vehicle speed MAE worsens from 1.18 → 1.91 m/s. Gap and closing speed stay about the same.

### 4.4 Ego position · road · stop line · pedestrians — H3

| Output | Accuracy |
|---|---|
| `lane_offset` | MAE 0.32 m, median 0.20 m, within 0.3 m 66 %, within 0.5 m 82 %. **Detection of deviation over 1 m is weak** (see below) |
| `heading_err` | MAE 1.4° |
| `lane_width` | MAE 0.44 m |
| `dist_road_left` / `dist_road_right` (within 10 m) | MAE 1.92 / 1.09 m |
| `lane_left_exists` / `lane_right_exists` | AUC 0.930 / 0.940 |
| `oncoming_left` | AUC 0.897 |
| `stop_line.present` / `dist` | AUC 0.865 / MAE 14 m (reference only) |
| `vru.present` / `gap` | AUC 0.832 / MAE 10 m (reference only) |

**Lane deviation detection** (true |offset| > 1 m, 7 % of timestamps): `abs(lane_offset) > 0.6` gives precision 33 %, recall 29 %; `> 0.8` gives 49 % / 17 %. Many of the labels with more than 1 m offset are on roads without lane markings, which are hard to get right from images. For a deviation guard, combine `dist_road_*`, adjacent-lane occupancy, and the existing route guard.

### 4.5 Guard operating points — H3 (`reports/OPS_h3.md`)

**Rear-vehicle risk** (ego-lane rear vehicle TTC < 4 s, while moving; true rate 2.1 %)

| Rule (k = how far the 80 % interval width is pulled toward the risky side) | Precision | Recall | Firing rate |
|---|---|---|---|
| `R0.present > 0.5`, k = −0.5 (conservative) | 80 % | 33 % | 0.9 % |
| k = 0 (mean value) | 64 % | 58 % | 1.9 % |
| k = +0.5 | 39 % | 82 % | 4.4 % |
| k = +1.0 (sensitive) | 23 % | 92 % | 8.5 % |
| Reference: deployed heads (TTC probability > 0.8, rule C) | 25 % | 79 % | 5.3 % |

- On b2hold at k = 0: precision 73 %, recall 64 % (deployed heads 38 % / 80 %).

**Lead vehicle departure** (ego stopped, lead vehicle within 40 m starts moving faster than 1 m/s)

| Rule | Recall | False firing on a stopped lead vehicle |
|---|---|---|
| `F0.present > 0.5 and F0.speed > 1.0` | 71 % | 3.5 % |
| `F0.present > 0.5 and F0.speed > 1.5` | 62 % | 2.3 % |
| `F0.present > 0.9 and F0.speed > 2.0` | 40 % | 1.3 % |
| Reference: deployed departure head v2 (p > 0.9) | 38 % | 2.8 % |

- False firing when only an adjacent-lane vehicle moves: 4.4 % (deployed heads 6.8 %).
- On b2hold: recall 77 % (deployed 53 %).

**Adjacent-lane occupancy within 10 m** (ahead or behind, while moving): left precision 86 %, recall 91 %; right 78 % / 93 %.

### 4.6 Harmonizer on / off (`reports/HARMONIZER.md`, `reports/HARMONIZER_LANE.md`, re-measured with v1.2 · v1.3 on 10-27)

Harmonizer-on scenes from H3 were rendered twice from the same pose, on · off, and compared in pairs (92 samples, 368 pairs). v1.2's existing outputs are the same as v1.1's.

| Item | Off MAE | On MAE | Difference (on − off, ± standard error) |
|---|---|---|---|
| Lead-vehicle gap | 1.88 m | 1.83 m | −0.06 ± 0.12 |
| Rear-vehicle gap | 2.38 m | 2.13 m | −0.25 ± 0.14 |
| Lead · rear closing speed | 1.24 / 0.87 m/s | 1.23 / 0.86 m/s | −0.02 / −0.01 |
| Adjacent-lane lead gap (right · left) | 1.99 · 3.59 m | 1.95 · 3.48 m | −0.05 · −0.11 |
| Presence accuracy | — | — | within ±0.5 %p |
| **Position relative to the painted lane center** (`lane_lines.offset`, v1.3; v1.2 was 0.141 → 0.170) | 0.151 m | **0.165 m** | **+0.014 ± 0.008** |
| Right line position (v1.3) | 0.299 m | 0.336 m | +0.037 ± 0.013 |
| Left line position (v1.3) | 0.238 m | 0.237 m | 0.000 |

- With the harmonizer on, as in the final evaluation, **vehicle perception stays the same or gets slightly better.**
- **Painted lane lines get slightly worse with the harmonizer on** (especially the right line). The lane-line labels are the teacher's values on the off renders. The teacher itself differs by only 2–4 cm between on · off, so this is a weakness on the student side.
- Even with it on, it is more accurate than v1.1's `lane_offset` (0.215 m).
- v1.3 is the version trained with 4× more exposure to harmonizer-on renders. Its on · off difference is half that of v1.2 (+0.014 m). Error on the on renders is 0.165 m, similar to v1.2 (0.170 m), and the right line is still weak with it on (D386 · D387).

### 4.7 Without the telephoto camera — H3 lead-vehicle gap median error
0–10 m 0.65 m · 10–20 m 2.03 m · 20–40 m 4.27 m · 40–80 m 9.45 m. Much worse than with the telephoto camera (0.47–0.52 / 1.05–1.26 / 1.89 / 4.55 m).

### 4.8 Comparison with v1 (variant E)
v1.1 (variant F) differs only in that all of encoder stage3 (9 blocks) was fine-tuned. Architecture and runtime cost are the same.
- Improved: lead · rear vehicle gaps (especially 10–15 m overestimation 26 → 17 %, 40–80 m 5.25 → 4.55 m), speed · closing speed, rear vehicles at all ranges.
- Slightly worse: ego lane position (MAE 0.305 → 0.319 m), road-edge distance, right-lane oncoming classification (AUC 0.83 → 0.75).
- The choice was made by a rule fixed before seeing the results (overall internal-validation composite score 2.966 → 2.833, 4.5 % improvement).
- The v1 checkpoint is kept as is at `weights/vm_v1_E_prev.pt`.

### 4.9 Painted lane lines (v1.3; v1.2 in parentheses) — H3 · b2hold, labels are values from the lane-detection teacher (CLRerNet) (`reports/LANE_*.md`; for v1.2, `LANE_*_v1.2.md`)

| Item | H3 | b2hold |
|---|---|---|
| Position relative to the painted lane center (`offset`) MAE | **0.128 m** (v1.2 0.134, v1.1 `lane_offset` 0.215) | **0.127 m** (0.133, 0.221) |
| Detecting offset > 0.6 m (`abs(offset) > 0.6`) precision / recall | 77 / 69 % (v1.2 76 / 63, v1.1 74 / 33) | 80 / 76 % (81 / 69, 78 / 29) |
| Detecting offset > 0.4 m | 78 / 71 % (79 / 66) | 80 / 80 % (81 / 75) |
| Line visible (`seen`) AUC left / right | 0.91 / 0.91 (0.90 / 0.91) | 0.91 / 0.89 (0.90 / 0.89) |
| Line visible precision / recall (0.5 threshold) left / right | 85 / 91 %, 83 / 88 % | 85 / 91 %, 81 / 86 % |

Other items (line position `lat` error, 20 m ahead, distance to the nearer line, heading difference) are in `reports/LANE_*.md`. They are broadly similar to v1.2 (left · right line `lat` median error about 0.12–0.16 m).

- **Label quality**: the teacher is used only for training and is not in the competition image. 48 H3 scenes not used for training were checked by eye.
  - Of 38 scenes where it drew lines, 34 were on the actual painted lines, 1 picked the line one lane further out, and 3 were hard to judge (fog · broken renders).
  - Of 10 scenes where it reported no lines, 3 missed lines (night · fog · an intersection center line).
  - Where a second detector (UFLDv2) sees the same line, the median position difference is 7–10 cm.

### 4.10 Lead vehicle in the ego's painted lane (v1.4) — H3 · b2hold (`reports/PAINTED_LEAD_*.md`), labels are the teacher's painted lines + recorded vehicle positions

| Item | H3 | b2hold |
|---|---|---|
| `painted_lead.present` AUC (precision / recall, 0.5 threshold) | **0.995** (99 / 92 %) | **0.995** (99 / 93 %) |
| `painted_lead.gap` median error (MAE) | 0.66 m (1.01 m) | 0.67 m (1.21 m) |
| `painted_lead.lat` median error | 0.26 m | 0.23 m |
| Detection AUC for "map lead vehicle F0 is outside the ego's painted lane": `1 − map_lead_in_lane` vs. map-based `abs(F0.lat)` alone | **0.945** vs 0.745 (56 cases) | **0.980** vs 0.816 (126 cases) |
| Flagging "outside" with `map_lead_in_lane < 0.5`: precision / recall | 37 / 62 % | 42 / 77 % |
| `present < 0.5` when the map lead vehicle is within 20 m but the ego's painted lane has no vehicle | 82 % (103 cases) | 85 % (139 cases) |

- The map lead vehicle being outside the ego's painted lane is rare (about 3 % of timestamps with labels). So the precision of the "outside" flag is low (about 40 %). Use it as a check when it disagrees with `F0`, rather than as a standalone blocking rule.

## 5. Guard rule tips

The numbers are operating points measured on the H3 holdout (`reports/OPS_h3.md`). The team sets the thresholds, but use the following as a starting point.

- **"Vehicle present / absent"**: `present > 0.5` is the default. For rules that must be sure of absence, such as "the road ahead is clear", set it lower, e.g. `present < 0.3`.
- **Conservative gap**: with `gap - 1.61 * gap_b` (lower end of the 80 % interval), the probability of reading less than the true gap is about 90 % (92 % for lead vehicles at 10–40 m). Use it for departure · acceleration rules.
- **How much to trust the lead-vehicle gap**: at 10–40 m, overestimates of more than 2 m mostly occur when the model is less confident, such as with a vehicle straddling a lane boundary. In those cases `present` is low and `gap_b` is wide (H3 lead vehicles at 10–40 m).

  | `F0.present` threshold | Lead vehicles kept | Overestimated by > 2 m | Within 1 m |
  |---|---|---|---|
  | None | 100 % | 23 % | 36 % |
  | ≥ 0.7 | 86 % | 18 % | 41 % |
  | ≥ 0.9 | 68 % | 13 % | 47 % |
- **Rear-vehicle risk (TTC)**: `ttc = gap / closing`. Tune sensitivity with k in `gap - k*1.61*gap_b`, `closing + k*1.61*closing_b`. Raising k makes it fire earlier and more often (operating-point table 4.5).
- **Lead vehicle departure** (when we are stopped): `F0.present > 0.5 and F0.speed > 1.0` means the lead vehicle has started moving. An adjacent-lane vehicle moving is rarely picked up in F0. Reducing this confusion was the main goal of this module.
- **Can we move over to an adjacent lane**: check `present` and `gap` of `F±1`, `R±1` (e.g. no vehicle within 10 m). **Always check `oncoming` (opposite direction) as well.** On many roads the left lane is the opposing lane. Also check `ego.lane_left_exists`, `ego.oncoming_left`, `ego.dist_road_*`.
- **Cut-ins**: check `lat_speed` (moving toward us: negative for a vehicle on the left, positive for one on the right) and `lat` of adjacent-lane vehicles.
- **How it will move next**: `move_1p6`, `move_3p2` were trained on the distance actually traveled in the logs. Use them to anticipate whether the lead vehicle will stop or start.
- **Red light · yield**: this module does not know about signals. Use it together with the stop intent in CoC (red light · yield · pedestrian).
- **Trust it less in turns · on curves** (added 10-27, measured on H3): if the ego heading changed by more than 5° over the last 2.4 s, errors grow and values fluctuate more from decision to decision. The numbers are for higher speeds (5 m/s or more).

  | Heading change over the last 2.4 s | Lead gap median error | Lead closing-speed error | Adjacent-lane presence accuracy | Lead gap jitter over 0.4 s |
  |---|---|---|---|---|
  | < 5° (straight) | 1.33 m | 0.59 m/s | 89.6 % | 0.29 m |
  | 5–20° (curve) | 3.13 m | 1.02 m/s | 85.5 % | 1.02 m |
  | > 20° (turn) | 2.06 m | 1.01 m/s | 82.3 % | 1.26 m |

  The heading change can be computed from the ego trajectory the driver receives. In these cases, set thresholds conservatively (use a wider `gap_b`) or average over a few decisions. A next version that reduces this weakness (better temporal fusion · memory across decisions) is in training (D384).
- **Lane deviation · line crossing (v1.2 · v1.3)**: use `lane_lines`. E.g. `left.seen > 0.5 and left.lat - 1.05 < 0.3` means within 0.3 m of the left line. Comparing the 10 m · 20 m-ahead values (`lat_10m`, `lat_20m`) with the planned trajectory's lateral position at the same distances shows in advance whether the plan crosses a line.
- **Is the lead vehicle really in the ego's lane (v1.4)**: before deciding from `lanes["F0"]`, check that it agrees with `painted_lead`. E.g. in a lead-departure decision, if `F0.present > 0.5` but `painted_lead.map_lead_in_lane < 0.3`, that vehicle may be in an adjacent lane. If the two gaps differ by more than 3 m, they may be looking at different vehicles.
- **Do not pull toward the lane center**: per scene, humans drive off the painted lane center by a median of 0.19 m, and in 14 % of scenes more than 0.5 m to one side (more so in wider lanes). Writing the guard as "do not cross the line" matches human driving better.
- **Smoothing (added 10-27, `reports/SMOOTHING.md`)**: 150 H3 runs were replayed with a decision every 0.1 s, to measure how guard-side smoothing changes jitter (change over 0.4 s − true change) and error (restarting when a new vehicle enters and the value jumps by more than 5 m · 2 m/s).

  | Method | Lead gap jitter | Lead gap error | Error when lead gap changes fast | Rear gap jitter | Rear closing-speed jitter |
  |---|---|---|---|---|---|
  | Raw | 0.260 m | 1.15 m | 2.84 m | 0.284 m | 0.197 m/s |
  | EMA 0.5 (`s = 0.5·new + 0.5·s`) | −17 % | +6 % | +11 % | −22 % | −12 % |
  | Mean of last 3 | −14 % | +6 % | +12 % | −17 % | −8 % |
  | EMA 0.2 | −27 % | +28 % | +46 % | −40 % | −28 % |

  Smoothing slows the response as much as it reduces jitter. Use raw values for urgent decisions (rear TTC, lead vehicle hard braking); for state decisions (lead departure, queue), about EMA 0.5 is reasonable. Strong smoothing (EMA 0.2) is not recommended, because error grows a lot when values change fast.
- **Decision period**: outputs are independent per call. If deciding every 1.6 s, adjusting the probability · interval thresholds gives a faster response than requiring two consecutive confirmations to block a single false firing.

## 6. Limitations

- **Training data**: 1,094 AlpaSim NuRec rendered scenes (DAgger · GT-following drive logs, plus hard moments re-rendered from poses offset ± from the human path). Other vehicles move as recorded.
- **Harmonizer**: the H3 holdout has only harmonizer-off renders. Harmonizer-on renders make up only 1,517 samples (half of the scenes) in training, so accuracy on harmonizer-on scenes was checked separately (Section 4).
- Outputs only **the 1 nearest vehicle per slot**. No vehicle ahead of the lead vehicle.
- **Long range**: beyond 40 m, gap error grows (median around 5 m). For distant vehicles, rely mainly on "present / absent".
- **Stop-line distance and pedestrian distance** have large errors (Section 4). For reference only.
- **Labels built from the map**: lane · road-edge labels come from the HD map. The map is laterally misaligned in each scene, so it was corrected with the human drive path, but 6 % of scenes could not be corrected and were left out of training.
  - **Correction (10-27 00:3x)**: measuring the painted lane lines directly from the images (lane detector CLRerNet, 1,179 human-driven scenes) showed that, per scene, humans drove off the painted lane center by a median of 0.19 m, and in 14 % of scenes more than 0.5 m to one side. The original map differed from the painted lines by only a median of 0.07 m (90 %: 0.31 m) as a per-scene average. So most of what was taken as 'map misalignment' was humans actually driving to one side, and the correction erased it. Therefore `lane_offset` should be read as the offset from 'the line the human usually drove'. Values relative to the painted lines (distance to the line, position relative to the lane center) are provided separately in the next version, which adds lane-line outputs (D382).
- **Painted lane lines (v1.2 · v1.3)**: uses only the front wide camera (no rear · side lines). `seen` is low at intersections, on roads without lines, and at night · in fog. Distances assume flat ground, so the 20 m-ahead values are less accurate on hills. Labels come from a lane detector, so places where the detector was wrong (the line one lane further out, in about 3 %) may have been learned as is.
- **Right after start**: `predict()` returns `None` for the first 2.4 s after the drive starts.
- If the **telephoto camera** is missing, lead-vehicle gap accuracy drops sharply.

## 6.5 Vision output table per decision point (for offline guard validation, added 10-27)

A table that lets you filter through recorded drives with exact replay (D256), instead of running closed loop every time a guard rule changes.

- **How it was built:** VAIL-plus (G1 225 hyb gv5e + fv2c) drive logs (rollout.asl) are re-read in log order. Camera JPEGs are fed to the module as the driver received them, and the result of calling `predict()` at each `driver_request` is written as one row (`code/vm_table.py`). Ego speed is the dynamic-state speed from the log.
- **Columns:**
  - Keys: `run`, `scene`, `session`, `tick` (driver_request index counting from 0), `t_now_us` (that request's time_now_us), `vis_t_us` (timestamp of the newest image used), `ego_speed_in`.
  - Outputs: all values from Section 2, flattened. E.g. `F0_gap`, `F0_gap_b`, `F0_closing`, `R0_ttc`, `ego_lane_offset`, `stop_dist`, `vru_present`. Lane-line versions add columns such as `ln_left_lat`. v1.4 also has painted_lead columns such as `pl_present`, `pl_gap`, `pl_map_lead_in_lane`.
  - Decisions within 2.4 s of the drive start have empty outputs (NaN). 96 % of decisions have outputs.
  - `is_rerun`: if the same scene appears in both the original run and a rerun (`_rerun`, `_fill`), **the rerun is the drive used for scoring** (the original run was cut off by an infrastructure error).
- **Matching with exact replay**: `tick` equals the `driver_request` order in the log. In a guard replay, the row with the same session and tick is the vision output the driver would have received at that moment.
- **Files** (`tables/`, model version in the name):

  | File | Logs | Model | Rows | Scenes |
  |---|---|---|---|---|
  | `vailplus_441L_v1.4.parquet` | Drives of the 441 that ran on this server (+ reruns) | **v1.4 (recommended)** | 40,203 | 221 |
  | `vailplus_441R_v1.4.parquet` | Drives of the 441 that ran remotely (+ reruns) | **v1.4** | 39,904 | 220 |
  | `vailplus_val182_v1.4.parquet` | Validation 182 | **v1.4** | 32,860 | 181 (1 scene has no decision log) |
  | `vailplus_*_v1.3.parquet` | Same as above | v1.3 | Same | Same (v1 columns and `ln_*` columns match v1.4; only the `pl_*` (painted_lead) columns are missing) |
  | `vailplus_*_v1.2.parquet` | Same as above | v1.2 | Same | Same (v1 columns match v1.3; only the `ln_*` columns differ) |
  | `vailplus_441L_v1.1.parquet` | 441, this server's half | v1.1 | 38,941 | 216 (earlier interim version, no lane-line columns. v1 columns match v1.2) |

## 7. Training method · reproduction

| Step | Code (`training/`) | Output |
|---|---|---|
| Frame · trajectory extraction (DAgger 3,322 + GT-following 1,683 drives) | `dg6_extract.py` (original: `<SFT_ROOT>/analysis/perc/`) | `<SFT_ROOT>/vf_frames/dg6` |
| New renders of hard moments (NRE, harmonizer set to the scene's value) | `a2_*.py` (same folder) | `<SFT_ROOT>/vf_frames/dg6r` |
| Lane-based labels (map + human-path correction) | `lane_labels.py` | `<bundle>/lane_labels2.parquet` |
| Index · weights · split (H3 200 scenes · b2hold holdout) | `vm_index.py --labels lane_labels2.parquet --out <SFT_ROOT>/vf_frames/vm2` | `vf_frames/vm2` |
| Training (4 GPUs, torchrun) | `vm_train.py --index vm2 --ft-blocks 9 --bs 6 --epochs 10 --l1-mean 1 --ego-weight` (v1.1; for v1, `--ft-blocks 6 --bs 8`) | Checkpoints |
| Prediction · calibration · metrics · tables | `vm_eval.py`, `vm_calib.py`, `vm_metrics.py`, `vm_export.py`, `vm_ops.py` | `reports/`, `data/` |

| v1.2 lane-line labels: unwarp the front wide camera into a flat virtual pinhole view, find lines with CLRerNet (primary) · UFLDv2 (check), and convert to distances on the ground (225k training clip-end timestamps) | `training/lanet/` (`lane_pseudo.py` → `lane_fields.py` → `build_vm3.py`) | `vf_frames/lanet/full`, `vf_frames/vm3` |
| v1.2 training: freeze v1.1 and train only 1 lane query + a 2-layer decoder (4 epochs × 40k clips, lr 3e-4, 4 GPUs) | `vm_train.py --index vm3 --lane-sep --init <v1.1 ep5.pt> --ft-blocks 9` | `vm_runs/L0_F_lanesep` ep2 |
| v1.3 training: same as v1.2, but harmonizer-on render clips weighted ×4 (3 GPUs) | Above + `--harm-weight 4` | `vm_runs/L0h_F_lanesep_harm4` ep3 |
| v1.4 labels: the teacher's left · right lines of the ego's lane + recorded vehicle trajectories → lead vehicle in the painted lane within 20 m, and whether F0 is inside it | `training/lanet/pl_labels.py` → `build_vm4.py` | `vf_frames/vm4` |
| v1.4 training: freeze v1.3 and train only 1 query + a 2-layer decoder (4 epochs × 40k, lr 3e-4, 4 GPUs) | `vm_train.py --index vm4 --lane-sep --pl-sep --init <v1.3>` | `vm_runs/PL_v13_plsep` ep0 |

How v1.2 was chosen: variant L, fine-tuned together with v1.1, was slightly more accurate on lane lines (0.123 m), but the mean lead-gap error of the existing outputs increased, so it failed the pre-set rule. So variant L0, which leaves the existing outputs unchanged, was chosen (D386).

Decision log: `<HOME>/jm/SFT/DECISIONS.md` D376 · D378 · D380 · D382 · D385 · D386 · D387.
