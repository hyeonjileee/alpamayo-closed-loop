#!/usr/bin/env python3
"""Make the prequantized W8 Alpamayo 1.5 artifact (15.25 GB, 29 files) from the Hugging Face checkpoints.

    # 1. the three snapshots, at the pinned revisions (the exporter runs offline; HF_TOKEN from the environment)
    hf download nvidia/Alpamayo-1.5-10B     --revision 7aba8293c09993f2e125c6819df05d7fa3e873ea
    hf download nvidia/Cosmos-Reason2-8B    --revision a9fae2cf89dc64db96b12860417f0eb403013bb9
    hf download Qwen/Qwen3-VL-2B-Instruct   --revision 89644892e4d85e24eaac8bacfd4f463576704203
    # 2. one GPU with >= 35 GiB free, the driver Python environment (environment/requirements-driver.lock + torchao==0.14.1)
    CUDA_VISIBLE_DEVICES=0 python src/vail_alpasim/training/quantization/run_export.py --output ARTIFACT_DIR

ARTIFACT_DIR must not exist yet. After the export this wrapper runs
`check_artifact.py ARTIFACT_DIR --install-submitted-manifest`, which compares the 29 files with the submitted artifact
and, if they are all identical, puts the submitted manifest back so the driver accepts the artifact unchanged.
Otherwise it prints the ALPAMAYO15_W8_MANIFEST_SHA256 value to run the new artifact with (see check_artifact.py).

The exporter (export_alpamayo15_prequantized_w8.py, alpamayo15_prequantized_w8.py, w8_bf16_lm_head_bundle/) is the
original code, unchanged. This wrapper only
  - puts its two modules where the original script imports them from (`alpasim_jm.alpamayo15_prequantized_w8`,
    `w8_bf16_lm_head_bundle.runtime.loader`, both in this folder);
  - lifts the original rule that the artifact and the export lock stay inside the team's plugin folder
    (--output may be anywhere; the lock defaults to this folder's .export.lock, git-ignored).
All other arguments are passed through (--output must be given as two words: --output DIR).
"""
from __future__ import annotations

import importlib
import os
import runpy
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent

args = sys.argv[1:]
want_help = bool({"-h", "--help"} & set(args))
if "--output" not in args and not want_help:
    sys.exit("give --output ARTIFACT_DIR")
if "--lock-path" not in args:
    args += ["--lock-path", str(HERE / ".export.lock")]
# the exporter sets these before its own imports; importing its module below must see them too
for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "UV_OFFLINE"):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="w8-export-mpl-"))

sys.path.insert(0, str(HERE))  # w8_bf16_lm_head_bundle/runtime, check_artifact
pkg = types.ModuleType("alpasim_jm")
pkg.__path__ = [str(HERE)]  # alpasim_jm.alpamayo15_prequantized_w8 -> ./alpamayo15_prequantized_w8.py
sys.modules["alpasim_jm"] = pkg
w8 = importlib.import_module("alpasim_jm.alpamayo15_prequantized_w8")
w8.JM_ROOT = Path(HERE.anchor)  # was: the plugin folder; the output check is `output.is_relative_to(JM_ROOT)`

sys.argv = [str(HERE / "export_alpamayo15_prequantized_w8.py"), *args]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as exit_:
    if exit_.code not in (0, None) or want_help:
        raise
if want_help:
    sys.exit(0)

from check_artifact import check  # noqa: E402

sys.exit(check(Path(args[args.index("--output") + 1]).expanduser().resolve(), install=True))
