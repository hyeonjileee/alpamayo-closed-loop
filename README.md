# alpamayo-closed-loop

Closed-loop driving with NVIDIA Alpamayo 1.5 (10B) in the AlpaSim simulator.

- **V1** runs the model in INT8 (weight-only) and reuses a cached plan between replans. It also adds CoC-CFG, a learned weighting of the model's chain-of-causation text.
- **V2** builds on V1:
  - fine-tunes the action expert (SFT, LoLa-DAgger, HIL-DAgger);
  - adds a safety harness around the planner (route guard, speed layer, Safety Vision).

Both are evaluated against the released model (**Baseline**) on the same 441 NuRec scenes.

**Submission.** The report gives the commit hash of the submission. That commit, tagged `final-report`, is the one graded.

## Quick start: the report's tables and GIFs

```bash
git clone https://github.com/hyeonjileee/alpamayo-closed-loop.git
cd alpamayo-closed-loop
pip install -r requirements.txt     # Pillow and numpy, for the GIFs
bash scripts/reproduce.sh
```

This needs only a CPU and takes about 2 minutes; a clean checkout took 127 s on Ubuntu 22.04 with Python 3.12.

| Step | Output |
|---|---|
| Tables A and C from `results/per_scene.csv` | `out/tables/`, compared byte for byte with the committed `results/tables/`. Any difference fails the run. |
| GIF inputs: downloads `gif_inputs.tar` (262 MB) from the GitHub Release `weights-v1`, then checks its SHA-256 | `_downloads/` |
| The 4 GIFs: 3 demos and 1 failure, 960x540 at 10 fps, plus the stills used in the report | `out/gifs/` |

`bash scripts/reproduce.sh --tables` rebuilds only the tables. It uses the Python 3 standard library and no network, and finishes in under a second.

Re-running the simulation itself is `--full` (see [Reproduction](#reproduction)).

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

- A scene **fails** on any of:
  - a 4 m lateral deviation from the human path;
  - going off-road;
  - an at-fault (front or lateral) collision.
- **Scene score** = min(progress / 0.8, 1) for a passed scene, and 0 for a failed one.
- **Peak VRAM, latency and wall clock** are reported measurements, not recomputed here. `results/runtime.csv` gives the source of each.

| Situation (scenes) | Baseline failed | V1 failed | V2 failed | V2: 4 m deviation | V2: off-road | V2: at-fault collision |
|---|---:|---:|---:|---:|---:|---:|
| Straight (226) | 74 (33 %) | 55 (24 %) | 11 (5 %) | 5 | 1 | 5 |
| Gentle curve (101) | 55 (54 %) | 39 (39 %) | 7 (7 %) | 5 | 0 | 2 |
| Lane change / shift (37) | 7 (19 %) | 5 (14 %) | 1 (3 %) | 1 | 0 | 0 |
| Left turn (34) | 19 (56 %) | 19 (56 %) | 9 (26 %) | 5 | 2 | 2 |
| Right turn (39) | 13 (33 %) | 16 (41 %) | 3 (8 %) | 2 | 1 | 0 |
| U-turn (4) | 2 (50 %) | 2 (50 %) | 3 (75 %) | 3 | 0 | 0 |
| All (441) | 170 | 136 | 34 | 21 | 4 | 9 |

The situation of each scene comes from the human (GT) path (`src/vail_alpasim/eval/scene_composition.py`):

- **Turns** have a net yaw of 60-150 deg; **U-turns** have 150 deg or more.
- Other paths are split by their lateral shape into straight, gentle curve, and lane change / shift.

## Evaluation setup

| Item | Setting |
|---|---|
| Scenes | `scenarios/eval_441.csv`: AlpaSim `nurec_curated_val`, 441 scenes (177 from NuRec release 26.01, 264 from 26.04). Training used `train.csv` (1,628 scenes) and `val.csv` (182); neither shares a scene with the 441. `excluded.csv` lists the pool scenes left out of training, with the reason. |
| Simulator | [NVlabs/alpasim](https://github.com/NVlabs/alpasim), branch `e2e_challenge`, preset `+e2e_challenge=ec2`: 6 cameras at 1080 px, external driver, 4 m corridor to the human path. |
| Renderer | Harmonizer off (`configs/alpasim/vail_renderer/no_harmonizer.yaml`; the ec2 preset already leaves it out). |
| Scorer | AlpaSim PR #215 ("Lateral Corridor Exit" bugfix), commit `1b024f0f065cf96816532a50e71e287bfc27f1f7`. |
| Rollouts | One rollout per scene, nothing re-sampled. |
| Seeds | Fixed in the images (`scenarios/seeds.txt`). Other agents replay the recorded log. |
| Baseline | AlpaSim's built-in Alpamayo 1.5 driver: BF16, a new plan every 0.1 s tick, 4 cameras. |

### How `results/per_scene.csv` was assembled

`results/per_scene.csv` holds one row per scene and model. It was put together from the logs of the evaluation runs; no run was repeated for this repository.

- **Baseline, Replan 1.6 s and VAIL+** come from evaluation runs scored with the PR #215 scorer.
- **V1** comes from its evaluation run of 2026-09-24, which was scored before PR #215. The 16 scenes whose result changes under PR #215 were re-scored with it.
- **V2** is built scene by scene from runs of successive harness versions, with a later version overriding an earlier one.
  - Each version adds or changes one rule. With the same image and the same scene, a drive is bit-for-bit repeatable. So a rollout in which the new rule never fires is identical to the previous version's rollout; this was checked at each version change.
  - A single 441-scene run of the final image was not made.
  - One scene (`d90fe123`) had no valid result in those runs. It was filled by a local run of the final image (4 m deviation, score 0).
- **Failure times** come from each failed rollout's `metrics.parquet`, using the scorer's own rules (`src/vail_alpasim/eval/scoring_events.py`).

## Reproduction

Two levels are provided. Nothing is retrained in either; the released weights are used.

| Command | What it does | Needs | Time |
|---|---|---|---|
| `bash scripts/reproduce.sh` | Rebuilds the tables and GIFs from the logged results | CPU, Python 3, Pillow, numpy | ~2 min |
| `bash scripts/reproduce.sh --full` | Re-runs the closed-loop evaluation of Baseline, V1 and V2 on the 441 scenes, then rebuilds the tables from the new runs | GPU, Docker, data and weights (below) | most of a day per model on one GPU |

### `--full`: re-run the closed-loop evaluation

**Requirements**
- Linux x86_64.
- One NVIDIA GPU with about 32 GB free. The V1 / V2 driver needs at most 16 GiB, plus the renderer and physics; the Baseline driver alone needs about 23 GiB.
- A driver that supports CUDA 12.8.
- Docker with the NVIDIA Container Toolkit.
- A Hugging Face account that has accepted the NuRec dataset terms and the Alpamayo 1.5 model license.
- Making the W8 artifact (step 3) needs a GPU with at least 35 GiB free.

Tokens are read from environment variables only (`HF_TOKEN`, `DINOV3_URL`) and are never written to disk.

```bash
export HF_TOKEN=<Hugging Face read token>

# 1. Simulator and scorer (PR #215)
git clone https://github.com/NVlabs/alpasim.git ~/alpasim
git -C ~/alpasim checkout 1b024f0f065cf96816532a50e71e287bfc27f1f7
cd ~/alpasim && source setup_local_env.sh && cd -
export ALPASIM_DIR=~/alpasim

# 2. Scenes and weights (into data/ and weights/, both git-ignored)
bash scripts/download_data.sh --eval            # the 441 scenes
export DINOV3_URL=<download URL from Meta>      # see scripts/download_weights.sh
bash scripts/download_weights.sh --all          # our weights, Alpamayo 1.5, DINOv3, torchvision encoders

# 3. W8 (INT8 weight-only) artifact of Alpamayo 1.5: 15.25 GB, 29 files
#    Use a Python 3.12 environment with:
#      uv pip install --no-deps -r environment/requirements-driver.lock
#      uv pip install torchao==0.14.1
#    The download commands for the three pinned snapshots are in the docstring of run_export.py.
CUDA_VISIBLE_DEVICES=0 python src/vail_alpasim/training/quantization/run_export.py --output ~/w8_artifact
python3 src/vail_alpasim/training/quantization/check_artifact.py ~/w8_artifact   # SHA-256 of all 29 files vs. the submitted artifact

# 4. Driver images (building needs no GPU)
git clone https://github.com/NVlabs/alpasim.git ~/alpasim-img
git -C ~/alpasim-img checkout 9177bd0bec547d7516cc77d1864e943780ef7e7a     # AlpaSim packages inside the images
bash environment/fetch_third_party.sh                                         # torchao 0.14.1, DINOv3 code
bash environment/build_images.sh base ~/alpasim-img ~/w8_artifact            # -> vail/base:9177bd0
bash environment/build_images.sh v1                                           # -> vail/v1:20260923
bash environment/build_images.sh v2                                           # -> vail/v2:20261031

# 5. Smoke test (6 scenes), then the full run
MODEL=v2 LIMIT=6 OUT=out/smoke/v2 bash scripts/run_eval.sh
bash scripts/reproduce.sh --full                # or: MODELS=v2 bash scripts/reproduce.sh --full
```

**What `--full` writes**
- `out/full/<model>/`: AlpaSim run directories and logs.
- `out/full/per_scene.csv`: the committed rows, with the rows of the re-run models replaced.
- `out/full/tables/`.

It also prints, for each re-run model, the committed and new pass counts and mean scores, and how many scenes flipped between pass and fail.

**What the image build checks**
- `environment/build_images.sh` compares every file under `/app` of a built image with the submitted image's file list (`environment/layouts/`, SHA-256 per file).
- Repository files that differ from the image copy only by removed internal paths or comments are listed there with their repository checksum.

**What to expect**
- **Same image, same server:** the team saw identical per-tick metrics.
- **A different GPU or driver version:** some scenes come out differently. Between the team's servers, the mean score differed by about 1 %.
- One local GPU ran 6 V2 scenes in 15 minutes, including the driver start.

**What was not re-run for this repository**
- `--full`, the image builds and the W8 export were written from the commands used for the submitted runs and images, but were not run end to end from this repository. Doing so would be a new 441-scene evaluation.
- The default mode above was run from a clean checkout.

## Repository layout

| Path | Contents |
|---|---|
| `src/vail_alpasim/driver/` | Driver code of the two submitted images: Alpamayo 1.5 INT8 runtime (`runtime/`), V1 and V2 entry points (`entry/`), CoC-CFG (`coc_cfg/`), route-text navigation (`nav/`), LoRA loading (`sft/`), value-function features used by the V2 entry point (`value_fn/`) |
| `src/vail_alpasim/harness/` | Safety harness around the planner: route guard, speed layer, vision guard, VRAM options |
| `src/vail_alpasim/safety_vision/` | Safety Vision model used by the harness at run time |
| `src/vail_alpasim/training/` | Training and analysis code: INT8 weight export (`quantization/`), CoC-CFG weighting (`coc_cfg_q/`), SFT and LoLa-DAgger (`sft_lola/`), HIL-DAgger (`hil_dagger/`), vision heads (`vision_heads/`), Safety Vision (`safety_vision/`) |
| `src/vail_alpasim/eval/` | Failure type and time from a rollout (`scoring_events.py`), driving situation of a scene (`scene_composition.py`) |
| `scripts/` | `reproduce.sh` (one command), `run_eval.sh` (closed-loop run of one model), `score_run.py` (AlpaSim results to per-scene rows), `make_tables.py`, `make_gifs.py`, data and weight downloads, `weights.sha256` |
| `environment/` | Dockerfiles of the base, V1 and V2 images; pinned driver environment (`requirements-driver.lock`, 207 packages); build, assembly and image-check scripts; file lists of the submitted images (`layouts/`); W8 artifact checksums |
| `configs/` | Environment variables of the V1 and V2 images (`v1.env`, `v2.env`); AlpaSim config used by `run_eval.sh` (`alpasim/`) |
| `scenarios/` | Scene lists (`eval_441.csv`, `train.csv`, `val.csv`, `excluded.csv`) and `seeds.txt` |
| `results/` | Per-scene results (`per_scene.csv`), model list, scene situations, runtime measurements, committed tables |
| `LICENSES/` | Licence texts of third-party code and weights |

## Environment and versions

| Component | Version |
|---|---|
| Driver images | Base `python:3.12.12-slim-bookworm`, pinned by digest. Python 3.12.12, torch 2.8.0 (CUDA 12.8 wheels), transformers 4.57.1, torchao 0.14.1 (vendored copy). Full list: `environment/requirements-driver.lock`. |
| AlpaSim | Simulator and scorer at `1b024f0` (PR #215). The driver-side packages inside the images come from `9177bd0` (alpasim-driver 0.51.0, alpasim_grpc 0.54.0, alpasim_utils 0.52.0). |
| Alpamayo 1.5 | `nvidia/Alpamayo-1.5-10B` at revision `7aba8293c09993f2e125c6819df05d7fa3e873ea` |
| DINOv3 code | facebookresearch/dinov3 at `6876159a11b4df116f30f667f8c9888617df0751` |
| Default reproduction | Python 3.8 or later (tables), plus Pillow and numpy (GIFs; tested with Pillow 12.3.0 and numpy 2.5.1) |

## Data, weights and licences

| What | Where it comes from | Licence | In this repository |
|---|---|---|---|
| Source code | this repository | Apache-2.0 (`LICENSE`) | yes |
| NuRec scenes | Hugging Face `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec` (gated) | dataset terms on its Hugging Face page | no: `scripts/download_data.sh` |
| Alpamayo 1.5 10B | Hugging Face `nvidia/Alpamayo-1.5-10B` (gated) | model OpenMDW-1.1, code Apache-2.0 | no: `scripts/download_weights.sh --alpamayo` |
| W8 artifact | exported from Alpamayo 1.5 (step 3 above) | as Alpamayo 1.5 | no: `run_export.py`, checked against `environment/w8_artifact_files.tsv` |
| Cosmos-Reason2-8B config, Qwen3-VL-2B processor | Hugging Face, pinned revisions (used by the W8 export) | see `LICENSES/` | no |
| Our trained weights: action-expert LoRA (HIL-DAgger G1, step 225), Safety Vision, vision heads, CoC-CFG Q networks, value-function files | GitHub Release `weights-v1` of this repository | LoRA: OpenMDW-1.1 (Alpamayo 1.5 derivative); models trained on DINOv3: DINOv3 License | no: `scripts/download_weights.sh`, checksums in `scripts/weights.sha256` |
| DINOv3 ConvNeXt-T | Meta, by request (not re-hosted) | DINOv3 License | no: `DINOV3_URL` |
| torchvision ConvNeXt-T, ResNet-18 | download.pytorch.org | torchvision | no: `scripts/download_weights.sh` |
| GIF inputs: V2's front camera re-rendered by the NuRec renderer from V2's logged poses, plus path overlays | GitHub Release `weights-v1` (`gif_inputs.tar`) | derived from the NuRec scenes | no: `scripts/reproduce.sh` |

About the V1 path in the GIF overlays: it comes from a later rerun of the same V1 image that kept the camera log. The failure type and time match the scored run (`scripts/make_gifs.py`).
