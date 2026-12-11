#!/usr/bin/env bash
# Closed-loop evaluation of one model on the 441 evaluation scenes (or any scene list), the way the team ran it:
# AlpaSim e2e_challenge ec2 preset (6 cameras 1080 px, renderer harmonizer off, 2 concurrent rollouts per driver),
# one rollout per scene, scored by AlpaSim's own aggregation (PR #215 scorer), on one local GPU.
#
#   MODEL=v2 ALPASIM_DIR=~/alpasim OUT=out/full/v2 scripts/run_eval.sh
#
# MODEL        baseline | v1 | v2
#                baseline = AlpaSim's built-in Alpamayo 1.5 driver (BF16, new plan every 0.1 s tick, 4 cameras),
#                           run from the base image of the AlpaSim checkout with the Hugging Face checkpoint
#                v1, v2   = the driver images of environment/build_images.sh
# ALPASIM_DIR  NVlabs/alpasim checkout at 1b024f0f065cf96816532a50e71e287bfc27f1f7 (e2e_challenge, PR #215),
#              set up with its setup_local_env.sh (uv environment, base image, renderer image)
# OUT          new output directory
# Optional     NUREC_DIR (default data/nurec, scripts/download_data.sh --eval), GPU (default 0),
#              IMAGE (default vail/v1:20260923, vail/v2:20261031), A15_DIR (baseline checkpoint, default
#              weights/alpamayo-1.5-10b from scripts/download_weights.sh --alpamayo), SCENES (default
#              scenarios/eval_441.csv), LIMIT=N (first N scenes, a smoke test), CONC (2), DRIVER_PORT (29881),
#              BASEPORT (30400)
#              ALPAMAYO15_W8_MANIFEST_SHA256 (only for an image built on a re-exported W8 artifact that is not
#              identical to the submitted one; passed to the V1 / V2 driver, see check_artifact.py)
# Result       OUT/per_scene.csv (scripts/score_run.py), one AlpaSim run dir per NuRec release, logs.
# Needs        one GPU with about 32 GB free for v1 / v2 (driver <= 16 GiB + renderer and physics; the baseline
#              driver alone needs about 23 GiB), Docker with the NVIDIA container runtime.
# Time         one local GPU ran 6 scenes in 15 min (v2, including driver start); plan on most of a day per model
#              for all 441 scenes. The official run of v2 (987 rollouts, 16 drivers on 4 GPUs) took 10,162 s.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${MODEL:?set MODEL to baseline, v1 or v2}"
: "${ALPASIM_DIR:?set ALPASIM_DIR to an AlpaSim checkout at 1b024f0f065cf96816532a50e71e287bfc27f1f7}"
: "${OUT:?set OUT to a new output directory}"
NUREC_DIR="${NUREC_DIR:-$ROOT/data/nurec}"
GPU="${GPU:-0}"
SCENES="${SCENES:-$ROOT/scenarios/eval_441.csv}"
LIMIT="${LIMIT:-0}"
CONC="${CONC:-2}"
DRIVER_PORT="${DRIVER_PORT:-29881}"
BASEPORT="${BASEPORT:-30400}"
A15_DIR="${A15_DIR:-$ROOT/weights/alpamayo-1.5-10b}"
case "$MODEL" in
  # the wizard wants an image name for the (external) driver service even when the driver runs outside compose
  baseline) MODEL_ID=baseline; IMAGE="${IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' alpasim-base | head -1)}" ;;
  v1) MODEL_ID=v1;      IMAGE="${IMAGE:-vail/v1:20260923}" ;;
  v2) MODEL_ID=vail_pp; IMAGE="${IMAGE:-vail/v2:20261031}" ;;
  *) echo "MODEL must be baseline, v1 or v2" >&2; exit 2 ;;
esac
SCORER=1b024f0f065cf96816532a50e71e287bfc27f1f7
[ "$(git -C "$ALPASIM_DIR" rev-parse HEAD)" = "$SCORER" ] \
  || { echo "ALPASIM_DIR must be checked out at $SCORER (the PR #215 scorer)" >&2; exit 1; }
[ -x "$ALPASIM_DIR/.venv/bin/alpasim_wizard" ] || { echo "run AlpaSim's setup_local_env.sh in $ALPASIM_DIR first" >&2; exit 1; }
if [ "$MODEL" = baseline ]; then
  [ -f "$A15_DIR/config.json" ] || { echo "no Alpamayo 1.5 checkpoint in $A15_DIR (scripts/download_weights.sh --alpamayo)" >&2; exit 1; }
else
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not found (environment/build_images.sh)" >&2; exit 1; }
fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
NAME="vail-eval-driver-$$"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/run_eval.log"; }

# Scene list -> one list per NuRec release (the renderer mounts one release directory per run).
python3 - "$SCENES" "$LIMIT" "$NUREC_DIR" "$OUT" <<'PY'
import csv, sys
from pathlib import Path
rows = [r for r in csv.DictReader(open(sys.argv[1])) if not r["scene_id"].startswith("#")]
limit = int(sys.argv[2])
rows = rows[:limit] if limit > 0 else rows
nurec, out = Path(sys.argv[3]), Path(sys.argv[4])
missing = [r["scene_id"] for r in rows
           if not (nurec / r["nurec_release"] / (Path(r["hf_path"]).parent.name + ".usdz")).exists()]
if missing:
    sys.exit(f"{len(missing)} scenes not downloaded to {nurec}, e.g. {missing[0]} (scripts/download_data.sh --eval)")
for rel in ("26.01", "26.04"):
    ss = [r["scene_id"] for r in rows if r["nurec_release"] == rel]
    (out / f"scenes_{rel}.txt").write_text("".join(s + "\n" for s in ss))
    print(f"{rel}: {len(ss)} scenes")
PY

stop_driver() {
  docker logs "$NAME" >>"$OUT/driver.log" 2>&1 || true
  docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap stop_driver EXIT

wait_ready() {  # the runtime probes the driver once and gives up, so wait until get_version answers
  "$ALPASIM_DIR/.venv/bin/python" - "$DRIVER_PORT" <<'PY'
import sys, time, grpc
from alpasim_grpc.v0.common_pb2 import Empty
from alpasim_grpc.v0.egodriver_pb2_grpc import EgodriverServiceStub
port, t0 = int(sys.argv[1]), time.monotonic()
while time.monotonic() - t0 < 1800:
    with grpc.insecure_channel(f"127.0.0.1:{port}") as ch:
        try:
            EgodriverServiceStub(ch).get_version(Empty(), timeout=10)
            print(f"driver ready after {time.monotonic() - t0:.0f} s"); sys.exit(0)
        except grpc.RpcError:
            pass
    time.sleep(5)
sys.exit("driver not ready after 30 min")
PY
}

start_driver() {  # $1 = run dir (baseline reads the driver config the wizard wrote there)
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  if [ "$MODEL" = baseline ]; then
    base_image=$(sed -n 's/^  base_image: //p' "$1/wizard-config.yaml" | tr -d "'\"")
    log "starting AlpaSim's Alpamayo 1.5 driver ($base_image) on GPU $GPU"
    docker run -d --name "$NAME" --init --network host --gpus "device=$GPU" --entrypoint bash -e HF_HUB_OFFLINE=1 \
      -v "$1:/mnt/output" -v "$ALPASIM_DIR/src:/repo/src" -v "$ALPASIM_DIR/plugins:/repo/plugins" \
      -v "$A15_DIR:/mnt/drivers/alpamayo1_5/Alpamayo-1.5-10B:ro" "$base_image" \
      -c "umask 0000; uv run -m alpasim_driver.main --config-path=/mnt/output --config-name=driver-config.yaml host=0.0.0.0 port=$DRIVER_PORT" >/dev/null
  else
    # the hardening of the official evaluation: read-only root, /tmp 2 GiB, /run 64 MiB, no capabilities
    log "starting $IMAGE on GPU $GPU"
    docker run -d --name "$NAME" --init --gpus "device=$GPU" \
      --read-only --tmpfs /tmp:rw,nosuid,size=2g --tmpfs /run:rw,nosuid,size=64m \
      --cap-drop ALL --security-opt no-new-privileges:true --pids-limit 1024 \
      ${ALPAMAYO15_W8_MANIFEST_SHA256:+-e ALPAMAYO15_W8_MANIFEST_SHA256} \
      --user 10001:10001 -p "127.0.0.1:$DRIVER_PORT:6789" "$IMAGE" >/dev/null
  fi
  wait_ready | tee -a "$OUT/run_eval.log"
}

runs=()
for REL in 26.01 26.04; do
  LIST="$OUT/scenes_$REL.txt"
  [ -s "$LIST" ] || continue
  RUN="$OUT/run_$REL"
  IDS="[$(sed "s/.*/'&'/" "$LIST" | paste -sd, -)]"
  extra=()
  [ "$MODEL" = baseline ] && extra=(driver=alpamayo1_5
    driver.model.checkpoint_path=/mnt/drivers/alpamayo1_5/Alpamayo-1.5-10B cameras=4cam_1080)
  log "$MODEL, release $REL: $(wc -l <"$LIST") scenes -> $RUN"
  # ec2 = the official preset; deploy / topology are overridden to run everything on one local GPU
  (cd "$ALPASIM_DIR" && \
   ALPASIM_DRIVER_HOST=localhost ALPASIM_DRIVER_PORT="$DRIVER_PORT" CONTESTANT_IMAGE="$IMAGE" \
   .venv/bin/alpasim_wizard +e2e_challenge=ec2 deploy=local topology=1gpu \
     "hydra.searchpath=[file://$ROOT/configs/alpasim]" +vail_renderer=no_harmonizer \
     wizard.log_dir="$RUN" wizard.baseport="$BASEPORT" wizard.run_method=NONE \
     scenes.local_usdz_dir="$NUREC_DIR/$REL" "scenes.scene_ids=$IDS" \
     "services.renderer.gpus=[$GPU]" "services.physics.gpus=[$GPU]" "services.trafficsim.gpus=[$GPU]" \
     runtime.simulation_config.n_rollouts=1 \
     runtime.endpoints.driver.n_concurrent_rollouts="$CONC" runtime.nr_workers="$CONC" \
     +runtime.endpoints.startup_timeout_s=900 eval.video.render_video=false ${extra[@]+"${extra[@]}"} \
  ) >"$OUT/wizard_$REL.log" 2>&1
  if [ "$MODEL" = baseline ] || [ ${#runs[@]} -eq 0 ]; then start_driver "$RUN"; fi
  export COMPOSE_PROJECT_NAME="vail-eval-$$-${REL/./}"
  (cd "$RUN" && ALPASIM_DRIVER_HOST=localhost ALPASIM_DRIVER_PORT="$DRIVER_PORT" \
     docker compose -f docker-compose.yaml up --no-recreate --remove-orphans --exit-code-from runtime-0) \
     >"$OUT/compose_$REL.log" 2>&1 || log "compose exited non-zero (see compose_$REL.log)"
  (cd "$RUN" && docker compose -f docker-compose.yaml down --remove-orphans) >>"$OUT/compose_$REL.log" 2>&1 || true
  [ "$MODEL" = baseline ] && stop_driver
  [ -f "$RUN/aggregate/results-summary.json" ] || { log "no $RUN/aggregate/results-summary.json"; exit 1; }
  runs+=("$RUN")
done

cat "$OUT"/scenes_26.0*.txt >"$OUT/scenes.txt"
"$ALPASIM_DIR/.venv/bin/python" "$ROOT/scripts/score_run.py" --model "$MODEL_ID" --scenes "$OUT/scenes.txt" \
  -o "$OUT/per_scene.csv" "${runs[@]}" | tee -a "$OUT/run_eval.log"
