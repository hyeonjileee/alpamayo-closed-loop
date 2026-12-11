"""B858 Q3 route driver + an SFT LoRA merged into the action expert at load time.

Same as /app/jm_b858q3/entrypoint.py, except that the model class is a subclass
that, right after the original model is loaded, wraps the expert's 252 Linears with
LoRA, loads the trained weights and folds them back in (W <- W + B·A·alpha/rank,
fp32 sum, one rounding to bf16). After that the model is the original structure
with new expert weights: same VRAM, same speed. Nothing else changes.

Env: JM_SFT_LORA (path to lora_final.pt), JM_SFT_RANK, JM_SFT_ALPHA.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

SFT_ROOT = Path(__file__).resolve().parent
B858_ROOT = Path("/app/jm_b858q3")
BASE_ROOT = Path(os.environ.get("JM_A15_W8_BUNDLE_ROOT", "/app/jm_fixed32")).resolve()
for root in (SFT_ROOT, B858_ROOT, BASE_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _load_base_adapter() -> Any:
    spec = importlib.util.spec_from_file_location("_jm_fixed32_challenge_adapter", BASE_ROOT / "challenge_adapter.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sft_model_class(base_cls):
    class SftB858Model(base_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            import torch
            import lora as lora_mod
            path = Path(os.environ["JM_SFT_LORA"])
            rank = int(os.environ.get("JM_SFT_RANK", "16"))
            alpha = float(os.environ.get("JM_SFT_ALPHA", str(2 * rank)))
            names = lora_mod.inject(self._model, rank=rank, alpha=alpha)
            state = torch.load(path, map_location="cpu")
            missing = [n for n, _ in self._model.named_parameters() if n.endswith(("lora_A", "lora_B")) and n not in state]
            if missing:
                raise RuntimeError(f"LoRA checkpoint misses {len(missing)} tensors, e.g. {missing[:2]}")
            lora_mod.load_state_dict(self._model, state)
            merged = lora_mod.merge_all_(self._model)
            report = {"schema": "jm_sft_lora_merge_v1", "event": "sft_lora_merged", "lora_path": str(path),
                      "lora_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rank": rank, "alpha": alpha,
                      "wrapped": len(names), "merged": merged}
            self._append_audit(report)
            print(json.dumps(report), flush=True)
    return SftB858Model


def main() -> None:
    base = _load_base_adapter()
    original_load_runtime = base.load_runtime

    def load_runtime(bundle_root: Path, loop: Any) -> Any:
        base._load_golden_driver(bundle_root)  # torchao vendor order, as in the B858 entrypoint
        import alpamayo15_runtime.adaptive_model as adaptive_model
        import alpamayo15_runtime.adaptive_service as adaptive_service
        from jm_b858q3_runtime import B858Q3RouteAdaptiveModel
        from route_nav.adapters import navigating_service_class

        original_model = adaptive_model.AdaptivePrequantizedW8AlpamayoModel
        original_service = adaptive_service.AdaptiveCachingEgoDriverService
        adaptive_model.AdaptivePrequantizedW8AlpamayoModel = _sft_model_class(B858Q3RouteAdaptiveModel)
        adaptive_service.AdaptiveCachingEgoDriverService = navigating_service_class(original_service)
        try:
            return original_load_runtime(bundle_root, loop)
        finally:
            adaptive_model.AdaptivePrequantizedW8AlpamayoModel = original_model
            adaptive_service.AdaptiveCachingEgoDriverService = original_service

    base.load_runtime = load_runtime
    base.main()


if __name__ == "__main__":
    main()
