# SPDX-License-Identifier: Apache-2.0

"""Export the Alpamayo 1.5 text-W8/BF16 checkpoint for the JM runtime."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
JM_ROOT = SCRIPT_PATH.parents[1]
OFFLINE_PACKAGES = JM_ROOT / ".offline-packages"
for import_path in (str(OFFLINE_PACKAGES), str(JM_ROOT)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

for name in (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "UV_OFFLINE",
):
    os.environ[name] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(JM_ROOT / ".mpl-cache"))

import torch
from alpasim_jm.alpamayo15_prequantized_w8 import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_CONSTRUCTOR_REPO,
    DEFAULT_CONSTRUCTOR_REVISION,
    DEFAULT_PROCESSOR_REPO,
    DEFAULT_PROCESSOR_REVISION,
    DEFAULT_SOURCE_REPO,
    DEFAULT_SOURCE_REVISION,
    export_prequantized_checkpoint,
)
from huggingface_hub import snapshot_download


def local_snapshot(repo_id: str, revision: str) -> Path:
    return Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_files_only=True,
        )
    ).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--source", default=DEFAULT_SOURCE_REPO)
    parser.add_argument("--source-revision", default=DEFAULT_SOURCE_REVISION)
    parser.add_argument("--constructor-repo", default=DEFAULT_CONSTRUCTOR_REPO)
    parser.add_argument("--constructor-revision", default=DEFAULT_CONSTRUCTOR_REVISION)
    parser.add_argument("--processor-repo", default=DEFAULT_PROCESSOR_REPO)
    parser.add_argument("--processor-revision", default=DEFAULT_PROCESSOR_REVISION)
    parser.add_argument("--max-shard-size", default="4GB")
    parser.add_argument(
        "--lock-path",
        default=str(
            JM_ROOT / "experiments/0819_alpamayo15_w8_bundle/runs/gpu1_export.lock"
        ),
    )
    parser.add_argument("--minimum-free-cuda-gib", type=float, default=35.0)
    return parser.parse_args()


def resolve_source(value: str, revision: str) -> Path:
    candidate = Path(value).expanduser()
    return (
        candidate.resolve() if candidate.exists() else local_snapshot(value, revision)
    )


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "export requires exactly one visible CUDA device; expose only the "
            "physical GPU 1 UUID"
        )
    device = torch.device("cuda:0")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    free_gib = free_bytes / 1024**3
    if free_gib < args.minimum_free_cuda_gib:
        raise RuntimeError(
            f"visible GPU has only {free_gib:.2f} GiB free; "
            f"required={args.minimum_free_cuda_gib:.2f} GiB"
        )
    source = resolve_source(args.source, args.source_revision)
    constructor = local_snapshot(args.constructor_repo, args.constructor_revision)
    processor = local_snapshot(args.processor_repo, args.processor_revision)
    lock_path = Path(args.lock_path).expanduser().resolve()
    if not lock_path.is_relative_to(JM_ROOT):
        raise ValueError(f"lock must stay below {JM_ROOT}: {lock_path}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "event": "export_preflight",
                "output": str(Path(args.output).expanduser().resolve()),
                "source": str(source),
                "constructor": str(constructor),
                "processor": str(processor),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "cuda_device": torch.cuda.get_device_name(device),
                "cuda_free_gib": round(free_gib, 3),
                "cuda_total_gib": round(total_bytes / 1024**3, 3),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        manifest = export_prequantized_checkpoint(
            source,
            args.output,
            constructor_metadata_path=constructor,
            processor_metadata_path=processor,
            device=device,
            max_shard_size=args.max_shard_size,
        )
    print(
        json.dumps(
            {
                "artifact": manifest["artifact_path"],
                "manifest_sha256": manifest["manifest_sha256"],
                "quantized_linear_count": manifest["quantization"][
                    "quantized_linear_count"
                ],
                "total_file_gib": round(manifest["total_file_bytes"] / 1024**3, 4),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
