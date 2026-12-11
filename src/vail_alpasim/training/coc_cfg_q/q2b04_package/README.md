# coc_cfg

Q2B04 is the final Q-guided Chain-of-Causation CFG policy used for our
Alpamayo 1.5 Waymo End-to-End Driving experiments. This folder is an isolated,
GitHub-ready source release: it contains the final implementation, fixed
120/358 validation split, frozen Q1 and Q2B04 policy heads, development
results, official leaderboard evidence, tests, and submission tooling.

The Waymo data, generated CoC/PPL records, D1/D2 replay files, and foundation
model weights are intentionally not distributed. A user can reproduce training
and Eval358 using only the Waymo E2E **validation TFRecords** plus the public
Alpamayo 1.5 checkpoint. The Waymo test TFRecords are needed only to make a
test-set submission.

## Results

These are historical official Waymo test-server measurements, not a claim that
either method is the current leaderboard best.

| Method | Official average | ADE 3 s | ADE 5 s | Eval358 stop-clamp RFS |
|---|---:|---:|---:|---:|
| Q1Argmax (`VAILQ1Argmax`) | 8.059928 | 1.1771341 | 2.6020281 | 8.291669553 |
| **Q2B04 (`VAILQ2B04`)** | **8.078128** | **1.1664115** | **2.595296** | **8.303211173** |

Full category scores and leaderboard screenshots are in
[`results/q1argmax`](results/q1argmax) and
[`results/q2b04`](results/q2b04). The frozen policy heads are under
[`checkpoints`](checkpoints). Every material frozen artifact is content-bound in
[`provenance/manifest.json`](provenance/manifest.json).

## What is included

- Final Waymo-to-PAI four-camera view transform, with the measured coverage in
  [`results/view_transform/final_result.json`](results/view_transform/final_result.json).
- Final low-DOF dynamics adapter and near-stop clamp, its frozen parameters,
  and development result.
- External-Qwen CoC generation, native Alpamayo perplexity extraction, forced
  CoC prefill, and two-branch CoC-CFG diffusion.
- D1 and D2 all-action replay collection.
- Q1Argmax training and Q1-warm-started Q2B04 training.
- Eval358 inference with the official Waymo Rater Feedback Score.
- Strict Waymo test submission creation and validation.

The deployed action is selected at every one of the 10 diffusion steps as:

`selected_w = argmax_w(mean(Q_0, Q_1, Q_2, Q_3) - 0.04 * abs(w - 1))`

The action set is `0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0`. CoC-CFG combines
the prompt-only and forced-CoC velocity fields as:

`v_guided = v_prompt + w * (v_forced_coc - v_prompt)`

Q1 uses D1. Q2 starts from the matching Q1 ensemble member and optimizes:

`L_Q2B04 = L_D2 + 0.4 * L_D1`

The supervised target for both replay stages is:

`target = clip(advantage - 0.08 * changed - 0.02 * abs(w - 1), -4, 4)`

## Requirements

- Linux and Python 3.12.
- A CUDA GPU capable of running `nvidia/Alpamayo-1.5-10B`; the original runs
  used bfloat16 and Alpamayo's default attention implementation.
- The official Alpamayo 1.5 package and checkpoint.
- TensorFlow and the Waymo Open Dataset proto modules for TFRecord access.
- Waymo E2E validation TFRecords named `val_*.tfrecord-*`.

Create an environment and install this package:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pip install "alpamayo1_5 @ git+https://github.com/NVlabs/alpamayo1.5.git"
python -m pip install tensorflow waymo-open-dataset-tf-2-12-0
```

If the Waymo wheel is unavailable for your Python/platform combination, install
the official Waymo evaluation environment and ensure
`waymo_open_dataset.protos.end_to_end_driving_data_pb2` and
`waymo_open_dataset.protos.end_to_end_driving_submission_pb2` are importable.
Alpamayo and Waymo installation terms take precedence over this convenience
example.

Verify the release before running a model:

```bash
q2b04 doctor
pytest
```

`doctor` validates artifact hashes and reports whether Alpamayo, TensorFlow,
and the Waymo proto modules are available.

## Validation data layout

Point `--waymo-root` to a directory like this:

```text
/path/to/waymo_e2e/
├── val_00000.tfrecord-00000-of-01000
├── val_00001.tfrecord-00001-of-01000
└── ...
```

The first preparation call builds `_val_frame_index.json` in that directory.
The bundled split covers all 478 validation scenes without overlap:

- `splits/train120.txt`: D1/D2 collection and Q training.
- `splits/eval358.txt`: held-out development evaluation.

Prepare portable scene caches:

```bash
q2b04 prepare \
  --waymo-root /path/to/waymo_e2e \
  --scene-ids splits/train120.txt \
  --output work/scenes/train120

q2b04 prepare \
  --waymo-root /path/to/waymo_e2e \
  --scene-ids splits/eval358.txt \
  --output work/scenes/eval358
```

Each cache contains the final view-transformed camera frames, 10 Hz ego
history, command, future trajectory, initial speed, and rater preferences read
directly from the validation proto. No separate private label cache is needed.

## Generate CoC and PPL

Q2B04 uses two distinct generations for every scene:

1. The forced CoC text is sampled from the Alpamayo Qwen VLM backbone using
   four front-wide frames and the released front-camera prompt.
2. The one-dimensional Q scene feature is perplexity computed from the logits
   of a separate native Alpamayo CoC generation. The external generation uses
   `top_p=0.98, temperature=0.6`; the locked native-perplexity generation uses
   `top_p=0.8, temperature=0.8`.

Generate one combined JSON record per scene:

```bash
q2b04 generate-coc \
  --scenes work/scenes/train120 \
  --output work/coc/train120 \
  --model-id nvidia/Alpamayo-1.5-10B

q2b04 generate-coc \
  --scenes work/scenes/eval358 \
  --output work/coc/eval358 \
  --model-id nvidia/Alpamayo-1.5-10B
```

The process is resumable. Failed scenes get `*.error.json` records and must be
resolved before collection or evaluation. Generated records are local
artifacts and are ignored by Git.

The released generator resets the native-CoC RNG to seed 42 for every scene,
so a fresh cache is reproducible. The historical sweep that supplied the
frozen checkpoints used the same `top_p=0.8, temperature=0.8` settings, but its
legacy runner fixed the RNG only when diffusion started, after native CoC
generation. Consequently, historical PPL values—especially the first scene of
each worker—are not promised to be bit-for-bit recoverable without the
non-distributed cache. This does not prevent validation-only retraining, but it
is one reason a fresh end-to-end run need not equal the official score exactly.

## Reproduce D1, Q1, D2, and Q2B04

D1 evaluates every action at each step and follows `w=1` for the remaining
steps. D2 evaluates the same branches but follows the raw, unpenalized Q1
ensemble argmax for continuation. Both use seeds 42 and 123, producing 2,400
groups and 16,800 rows from 120 scenes.

```bash
# D1
q2b04 capture \
  --stage d1 \
  --scenes work/scenes/train120 \
  --coc work/coc/train120 \
  --output work/replay/d1.npz
q2b04 check-replay work/replay/d1.npz

# Q1Argmax, four members
q2b04 train \
  --stage q1 \
  --d1 work/replay/d1.npz \
  --output work/checkpoints/q1

# D2, using the newly trained Q1
q2b04 capture \
  --stage d2 \
  --scenes work/scenes/train120 \
  --coc work/coc/train120 \
  --q1-dir work/checkpoints/q1 \
  --output work/replay/d2.npz
q2b04 check-replay work/replay/d2.npz

# Q2B04, matching-member Q1 warm starts
q2b04 train \
  --stage q2 \
  --d1 work/replay/d1.npz \
  --d2 work/replay/d2.npz \
  --q1-dir work/checkpoints/q1 \
  --output work/checkpoints/q2b04
```

Checkpoint selection is not based on training loss. Every epoch is evaluated
on the member's inherited 30-scene validation split using:

`selection_score = chosen_mean_advantage - 0.08 * changed_fraction - 0.45 * harmful_fraction`

Ties prefer fewer harmful decisions, then fewer changed decisions, then lower
validation RMSE. Q2 combines D2 and `0.4 * D1` validation mass in the same way.

The original D1/D2 files are not shipped because they contain generated replay
data. Their locked SHA-256 values are recorded in the provenance manifest for
auditing independently produced copies.

## Eval358

Evaluate the bundled main model:

```bash
q2b04 evaluate \
  --scenes work/scenes/eval358 \
  --coc work/coc/eval358 \
  --checkpoints checkpoints/q2b04 \
  --output work/eval358/q2b04
```

For Q1Argmax, change `--checkpoints` to `checkpoints/q1`. For a newly trained
model, point it to the corresponding directory under `work/checkpoints`.
`summary.json` reports raw and stop-clamp RFS/ADE; per-scene results and all 10
Q decisions are stored in `results/`.

The bundled Eval358 numbers are reference results from the frozen original
run. Exact end-to-end equality also depends on the same Alpamayo checkpoint,
software stack, historical generated CoC/PPL cache, and GPU numerics.

## Create a Waymo test submission

The hidden test split has no local RFS or future labels. Test inference and
archive creation therefore additionally require the Waymo E2E test TFRecords
and the official `test_sequence_frames_for_submission.json` mapping. Validation
data alone is sufficient for all earlier training and evaluation steps.

```bash
q2b04 prepare \
  --waymo-root /path/to/waymo_e2e \
  --split test \
  --scene-ids /path/to/test_sequence_frames_for_submission.json \
  --output work/scenes/test1505

q2b04 generate-coc \
  --scenes work/scenes/test1505 \
  --output work/coc/test1505

q2b04 evaluate \
  --scenes work/scenes/test1505 \
  --coc work/coc/test1505 \
  --scene-ids /path/to/test_sequence_frames_for_submission.json \
  --checkpoints checkpoints/q2b04 \
  --output work/test1505/q2b04

cp examples/submission_metadata.json work/submission_metadata.json
# Edit the copied identity fields before continuing.
q2b04 submit \
  --results work/test1505/q2b04/results \
  --frames /path/to/test_sequence_frames_for_submission.json \
  --metadata work/submission_metadata.json \
  --output work/submission

q2b04 validate-submission \
  work/submission/Q2B04-reproduction.tar.gz \
  --frames /path/to/test_sequence_frames_for_submission.json \
  --method-name Q2B04-reproduction
```

The validator fails closed on missing/duplicate frames, invalid trajectory
shape, non-finite values, wrong submission type, metadata mismatch, or an
unexpected archive layout. Do not report a local test RFS: the test score only
exists after server evaluation.

## Final view transform and stop-clamp

Run the final LUT coverage check with:

```bash
q2b04 view-transform-check
```

The final four target cameras are 1920 x 1080. Valid-pixel coverage is 78.4508%
for cross-left, 81.1265% for front-wide, 79.1688% for cross-right, and 100% for
front-tele. The implementation includes source selection, polynomial camera
projection, remapping, and the final invalid-bottom cleanup.

The stop-clamp converts the 64 normalized Alpamayo action tokens to physical
acceleration/curvature, applies the frozen global residual, prevents reverse
motion, suppresses negative acceleration below 0.3 m/s, and rolls the result
to the Waymo 20-point 4 Hz grid. On its 478-scene development source, RFS moved
from 8.307105829 to 8.310876846. This development result is separate from the
Q1/Q2 Eval358 and official test results.

## Repository layout

```text
q2b04/
├── checkpoints/          # frozen four-member Q1 and Q2B04 policy heads
├── configs/              # final protocol and stop-clamp parameters
├── examples/             # submission metadata template
├── provenance/           # artifact hashes and experimental lineage
├── results/              # development and official evidence
├── splits/               # fixed validation-only 120/358 split
├── src/q2b04/            # standalone implementation and CLI
└── tests/                 # deterministic unit/contract tests
```

## License and data policy

Release code is Apache-2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
Waymo data, Alpamayo/Qwen weights, and third-party packages are not covered by
this repository's license. Do not commit TFRecords, scene caches, CoC records,
replays, evaluation outputs, or foundation-model checkpoints. The supplied
`.gitignore` excludes them by default.
