# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Standalone runtime for the immutable Alpamayo 1.5 W8 release bundle."""

from .loader import (
    ARTIFACT_DIRNAME,
    EXPECTED_MANIFEST_SHA256,
    CpuOffloadedEmbedding,
    load_prequantized_checkpoint,
    verify_artifact,
)

__all__ = [
    "ARTIFACT_DIRNAME",
    "EXPECTED_MANIFEST_SHA256",
    "CpuOffloadedEmbedding",
    "load_prequantized_checkpoint",
    "verify_artifact",
]
