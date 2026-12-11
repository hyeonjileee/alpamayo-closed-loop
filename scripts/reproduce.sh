#!/usr/bin/env bash
# One command from a clean checkout to the report's tables and GIFs.
#
#   bash scripts/reproduce.sh            # tables + GIFs from the logged results (CPU only, a few minutes)
#   bash scripts/reproduce.sh --tables   # tables only (Python 3 standard library, under a second)
#   bash scripts/reproduce.sh --full     # re-run the closed-loop evaluation of Baseline, V1 and V2 on the 441
#                                        # scenes, then rebuild the tables from the new runs (GPU, see below)
#
# Default
#   1. scripts/make_tables.py --check   Tables A-C from results/per_scene.csv -> out/tables/, compared byte for byte
#                                       with the committed copy in results/tables/
#   2. gif_inputs.tar                   GitHub Release "weights-v1" of this repository -> _downloads/ (sha256-checked)
#   3. scripts/make_gifs.py             the 4 GIFs (3 demos + 1 failure) and their stills -> out/gifs/
#                                       (needs Pillow and numpy: pip install -r requirements.txt)
#
# --full (nothing is retrained; the released weights are used)
#   Needs: a GPU with about 32 GB free, Docker with the NVIDIA container runtime, an AlpaSim checkout at
#   1b024f0f065cf96816532a50e71e287bfc27f1f7 set up with its setup_local_env.sh (export ALPASIM_DIR=...),
#   the 441 scenes (scripts/download_data.sh --eval), the weights (scripts/download_weights.sh --all) and the
#   V1 / V2 images (environment/build_images.sh). README "Reproduction" lists the steps.
#   MODELS="baseline v1 v2" (default) chooses the models; models not re-run keep their committed rows.
#   Writes out/full/<model>/ (AlpaSim runs, logs), out/full/per_scene.csv and out/full/tables/, and prints the
#   committed and the new pass count and mean score per model. Expect most of a day per model on one GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
REPO="${RELEASE_REPO:-hyeonjileee/alpamayo-closed-loop}"
TAG="${WEIGHTS_TAG:-weights-v1}"
GIF_TAR_SHA256=65bdb1c8a0705cc41832aa47f2f5f57470b0bdecba2f044aa8b7364a60439c40
mode="${1:-default}"
t0=$(date +%s)

tables() {
  echo "== tables"
  rm -rf out/tables
  python3 scripts/make_tables.py --check >/dev/null
  echo "Tables A-C rebuilt in out/tables/ and identical to results/tables/"
}

gifs() {
  echo "== GIFs"
  python3 -c "import PIL, numpy" 2>/dev/null || { echo "needs Pillow and numpy: pip install -r requirements.txt" >&2; exit 1; }
  if [ ! -d _downloads/gif_inputs ]; then
    mkdir -p _downloads
    tar_path=_downloads/gif_inputs.tar
    if [ ! -s "$tar_path" ]; then
      curl -fL --retry 3 -o "$tar_path.part" "https://github.com/$REPO/releases/download/$TAG/gif_inputs.tar"
      mv "$tar_path.part" "$tar_path"
    fi
    echo "$GIF_TAR_SHA256  $tar_path" | sha256sum -c -
    tar -xf "$tar_path" -C _downloads
  fi
  rm -rf out/gifs
  python3 scripts/make_gifs.py --out out/gifs
  ls -l out/gifs/*.gif
}

full() {
  : "${ALPASIM_DIR:?export ALPASIM_DIR=<AlpaSim checkout at 1b024f0f065cf96816532a50e71e287bfc27f1f7>}"
  models="${MODELS:-baseline v1 v2}"
  for m in $models; do
    echo "== closed loop: $m"
    MODEL="$m" OUT="out/full/$m" bash scripts/run_eval.sh
  done
  python3 - "$models" <<'PY'
import csv, sys
from collections import defaultdict
ids = {"baseline": "baseline", "v1": "v1", "v2": "vail_pp"}
rerun = [ids[m] for m in sys.argv[1].split()]
old = list(csv.DictReader(open("results/per_scene.csv")))
new = {m: list(csv.DictReader(open(f"out/full/{k}/per_scene.csv"))) for k, m in ids.items() if m in rerun}
rows = [r for r in old if r["model"] not in rerun] + [r for m in rerun for r in new[m]]
with open("out/full/per_scene.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(old[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
def summ(rs):
    return sum(r["passed"] == "True" for r in rs), sum(float(r["score"]) for r in rs) / len(rs)
before = defaultdict(list)
for r in old:
    before[r["model"]].append(r)
print("model      committed (passed / mean)   re-run (passed / mean)   scenes that flipped pass <-> fail")
for m in rerun:
    o = {r["scene_id"]: r for r in before[m]}
    flips = sum(o[r["scene_id"]]["passed"] != r["passed"] for r in new[m] if r["scene_id"] in o)
    (pa, ma), (pb, mb) = summ(before[m]), summ(new[m])
    print(f"{m:10s} {pa:4d} / {ma:.4f}               {pb:4d} / {mb:.4f}            {flips}")
PY
  rm -rf out/full/tables
  python3 scripts/make_tables.py --per-scene out/full/per_scene.csv --out out/full/tables >/dev/null
  echo "tables from the re-run: out/full/tables/ (runtime rows are the reported measurements, not re-measured)"
}

case "$mode" in
  default) tables; gifs ;;
  --tables) tables ;;
  --full) full ;;
  -h|--help) sed -n 2,25p "$0"; exit 0 ;;
  *) echo "unknown option $mode (use --tables or --full, or no option)" >&2; exit 2 ;;
esac
echo "done in $(( $(date +%s) - t0 )) s"
