#!/usr/bin/env bash
# Download the NuRec scenes used in this repo from Hugging Face.
#
# The scenes are NOT redistributed here. They come from the gated dataset
# nvidia/PhysicalAI-Autonomous-Vehicles-NuRec: open its Hugging Face page, accept the usage agreement with
# your account, create a read token, and export it before running this script:
#
#     export HF_TOKEN=hf_...            # read from the environment only, never written to disk by this script
#     bash scripts/download_data.sh --gif           # the 4 scenes of the report GIFs (~1-2 GB)
#     bash scripts/download_data.sh --eval          # all 441 evaluation scenes (large)
#     bash scripts/download_data.sh --list FILE.csv # any scene list with columns scene_id,nurec_release,hf_path
#
# Files land in $NUREC_DIR (default: data/nurec), one <release>/<uuid>.usdz per scene, the same layout
# AlpaSim's scene cache uses. Already downloaded files are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${NUREC_DIR:-$ROOT/data/nurec}"
REPO_ID="nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
GIF_SCENES="637fd51a 09528162 403d558a c4a58f83"   # 3 demos + 1 failure (scripts/make_gifs.py)

mode="${1:---gif}"
case "$mode" in
  --gif)  list="$ROOT/scenarios/eval_441.csv"; only="$GIF_SCENES" ;;
  --eval) list="$ROOT/scenarios/eval_441.csv"; only="" ;;
  --list) list="${2:?--list needs a CSV path}"; only="" ;;
  -h|--help) sed -n 2,15p "$0"; exit 0 ;;
  *) echo "unknown option $mode (use --gif, --eval or --list FILE)" >&2; exit 2 ;;
esac

if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN is not set. Accept the dataset agreement at https://huggingface.co/datasets/$REPO_ID," >&2
  echo "then: export HF_TOKEN=<your read token>" >&2
  exit 1
fi
python3 -c "import huggingface_hub" 2>/dev/null || { echo "pip install 'huggingface_hub>=0.24'" >&2; exit 1; }

mkdir -p "$OUT"
python3 - "$list" "$OUT" "$REPO_ID" "$only" <<'PY'
import csv, os, shutil, sys, tempfile, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

lst, out, repo, only = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4].split()
rows = [r for r in csv.DictReader(open(lst)) if not r["scene_id"].startswith("#")]
if only:
    rows = [r for r in rows if any(r["scene_id"].removeprefix("clipgt-").startswith(s) for s in only)]
    assert len(rows) == len(only), f"expected {len(only)} scenes, found {len(rows)}"
done = 0
for r in rows:
    uuid = Path(r["hf_path"]).parent.name
    dst = out / r["nurec_release"] / f"{uuid}.usdz"
    if dst.exists():
        done += 1
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        # token: huggingface_hub reads HF_TOKEN from the environment
        p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=r["hf_path"],
                            revision=r["nurec_release"], local_dir=tmp)
        with zipfile.ZipFile(p) as z:
            z.testzip()
        shutil.move(p, dst)
    done += 1
    print(f"[{done}/{len(rows)}] {r['scene_id']} -> {dst}")
print(f"{done} scenes in {out}")
PY
