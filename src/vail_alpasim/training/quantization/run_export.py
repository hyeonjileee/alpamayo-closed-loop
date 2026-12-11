#!/usr/bin/env python3
"""Make the prequantized W8 Alpamayo 1.5 artifact (15.25 GB, 29 files) from the Hugging Face checkpoints.

    # 1. the three snapshots, at the pinned revisions (the exporter runs offline)
    hf download nvidia/Alpamayo-1.5-10B     --revision 7aba8293c09993f2e125c6819df05d7fa3e873ea
    hf download nvidia/Cosmos-Reason2-8B    --revision a9fae2cf89dc64db96b12860417f0eb403013bb9
    hf download Qwen/Qwen3-VL-2B-Instruct   --revision 89644892e4d85e24eaac8bacfd4f463576704203
    # 2. one GPU with >= 35 GiB free, the driver Python environment (environment/requirements-driver.lock + torchao==0.14.1)
    CUDA_VISIBLE_DEVICES=0 python src/vail_alpasim/training/quantization/run_export.py --output ARTIFACT_DIR
    # 3. compare with the submitted artifact
    python3 src/vail_alpasim/training/quantization/check_artifact.py ARTIFACT_DIR

This wrapper only puts the two exporter modules where the original script imports them from
(`alpasim_jm.alpamayo15_prequantized_w8` and `w8_bf16_lm_head_bundle.runtime.loader`, both copied into this folder)
and then runs export_alpamayo15_prequantized_w8.py unchanged. All arguments are passed through.
"""
from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent

if "--output" not in sys.argv[1:] and not {"-h", "--help"} & set(sys.argv[1:]):
    sys.exit("give --output ARTIFACT_DIR")
sys.path.insert(0, str(HERE))  # w8_bf16_lm_head_bundle/runtime
pkg = types.ModuleType("alpasim_jm")
pkg.__path__ = [str(HERE)]  # alpasim_jm.alpamayo15_prequantized_w8 -> ./alpamayo15_prequantized_w8.py
sys.modules["alpasim_jm"] = pkg
sys.argv[0] = str(HERE / "export_alpamayo15_prequantized_w8.py")
runpy.run_path(sys.argv[0], run_name="__main__")
