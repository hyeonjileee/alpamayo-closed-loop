# alpamayo-closed-loop

Closed-loop driving with NVIDIA Alpamayo 1.5 (10B) in the AlpaSim simulator. V1 runs the model in INT8 with a cached
plan reused between replans; V2 adds fine-tuning (SFT, LoLa-DAgger, HIL-DAgger) and a safety harness around the planner.
Both are evaluated on the same 441 NuRec scenes as the released model (Baseline).

> **Status: work in progress.** This commit contains the source code, scenario lists, configs and per-scene results for
> Baseline, V1, Replan 1.6 s, VAIL+ and V2. Still to come: per-scene results for the intermediate stages (Table B),
> the weights Release, the container and lockfile, the GIF inputs and `scripts/reproduce.sh`.
> Only the commit written in the report is the submission.

## Results (eval 441)

| eval 441 | Baseline | V1 | V2 | Criterion | V1 meets | V2 meets |
|---|---:|---:|---:|---:|---:|---:|
| Passed scenes | 271 | 305 | 407 | > Baseline | yes | yes |
| Failed scenes | 170 | 136 | 34 | < Baseline | yes | yes |
| Mean scene score | 0.5782 | 0.6523 | 0.9027 | > Baseline (3 decimals) | yes | yes |
| 4 m deviation scenes | 104 | 66 | 21 | diagnostic |  |  |
| Off-road scenes | 49 | 43 | 4 | diagnostic |  |  |
| At-fault collision scenes | 17 | 27 | 9 | diagnostic |  |  |
| Peak VRAM | 23,552 MiB (23.0 GiB) | 16,074 MiB (15.7 GiB) | 15,850 MiB (15.5 GiB) | <= 16 GiB (16,384 MiB) | yes | yes |
| Latency per Drive call | 1.10 s | 0.23 s | 0.22 s | <= Baseline | yes | yes |
| Wall clock, 987 official rollouts | over the limit (not submittable) | 9,960 s | 10,162 s | <= 14,400 s | yes | yes |

- eval 441 = NVIDIA nurec_curated_val, one rollout per scene, scorer AlpaSim PR #215 (commit 1b024f0).
- Scene score = min(progress / 0.8, 1), 0 for a failed scene. A scene fails on a 4 m lateral deviation from the human path, off-road, or an at-fault (front or lateral) collision.
- Peak VRAM, latency and wall clock are reported measurements (results/runtime.csv lists the source of each); they are not recomputed here.

| Situation (scenes) | Baseline failed | V1 failed | V2 failed | V2: 4 m deviation | V2: off-road | V2: at-fault collision |
|---|---:|---:|---:|---:|---:|---:|
| Straight (226) | 74 (33 %) | 55 (24 %) | 11 (5 %) | 5 | 1 | 5 |
| Gentle curve (101) | 55 (54 %) | 39 (39 %) | 7 (7 %) | 5 | 0 | 2 |
| Lane change / shift (37) | 7 (19 %) | 5 (14 %) | 1 (3 %) | 1 | 0 | 0 |
| Left turn (34) | 19 (56 %) | 19 (56 %) | 9 (26 %) | 5 | 2 | 2 |
| Right turn (39) | 13 (33 %) | 16 (41 %) | 3 (8 %) | 2 | 1 | 0 |
| U-turn (4) | 2 (50 %) | 2 (50 %) | 3 (75 %) | 3 | 0 | 0 |
| All (441) | 170 | 136 | 34 | 21 | 4 | 9 |

- Situation from the human (GT) path: net yaw for turns (60-150 deg) and U-turns (>= 150 deg); straight paths split into straight, gentle curve and lane change / shift by their lateral shape (src/vail_alpasim/eval/scene_composition.py).

## Rebuild the tables

```bash
python3 scripts/make_tables.py --check
```

Python 3 standard library only, CPU, under a second. Tables are written to `out/tables/`; `--check` compares them
with the committed copy in `results/tables/` and exits with 1 on any difference.

## Repository layout

| Path | Contents |
|---|---|
| `src/vail_alpasim/driver/` | Driver code of the two submitted images: Alpamayo 1.5 INT8 runtime (`runtime/`), V1 and V2 entry points (`entry/`), CoC-CFG (`coc_cfg/`), route-text navigation (`nav/`), LoRA loading (`sft/`), value-function features used by the V2 entry point (`value_fn/`) |
| `src/vail_alpasim/harness/` | Safety harness around the planner: route guard, speed layer, vision guard, VRAM options |
| `src/vail_alpasim/safety_vision/` | Safety Vision model used by the harness at run time |
| `src/vail_alpasim/training/` | Training and analysis code: INT8 weight export (`quantization/`), CoC-CFG weighting (`coc_cfg_q/`), SFT and LoLa-DAgger (`sft_lola/`), HIL-DAgger (`hil_dagger/`), vision heads (`vision_heads/`), Safety Vision (`safety_vision/`) |
| `src/vail_alpasim/eval/` | Failure type and time from a rollout (`scoring_events.py`), driving situation of a scene (`scene_composition.py`) |
| `environment/layouts/` | Every file of the two submitted images: path, size, SHA-256 and where it is in this repository |
| `configs/` | Environment variables of the V1 and V2 images |
| `scenarios/` | Scene lists (`eval_441.csv`, `train.csv`, `val.csv`, `excluded.csv`) and `seeds.txt` |
| `results/` | Per-scene results, model list, scene situations, runtime measurements and the committed tables |
| `scripts/` | Data and weight downloads, table and GIF builders |
| `LICENSES/` | Licence texts of third-party code and weights |

## Data and weights

- NuRec scenes are not redistributed. `scripts/download_data.sh` fetches them from Hugging Face
  (`nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`); it needs `HF_TOKEN` and the dataset terms accepted on Hugging Face.
- Alpamayo 1.5 weights: `scripts/download_weights.sh --alpamayo` (gated model on Hugging Face, `HF_TOKEN`).
  Our trained weights will be attached to the GitHub Release `weights-v1`; `scripts/weights.sha256` lists their checksums.
- No credentials are stored in this repository; tokens are read from environment variables only.

## License

Code in this repository: Apache-2.0 (`LICENSE`). Third-party code and model weights keep their own licences; the texts
are in `LICENSES/`.
