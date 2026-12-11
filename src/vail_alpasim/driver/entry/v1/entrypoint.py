"""Install the B858 Q3/route overlay, then run the reviewed challenge server."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

OVERLAY_ROOT = Path(__file__).resolve().parent
BASE_ROOT = Path(os.environ.get("JM_A15_W8_BUNDLE_ROOT", "/app/jm_fixed32")).resolve()
for root in (OVERLAY_ROOT, BASE_ROOT):
    value = str(root)
    if value not in sys.path:
        sys.path.insert(0, value)


def _load_base_adapter() -> Any:
    path = BASE_ROOT / "challenge_adapter.py"
    spec = importlib.util.spec_from_file_location("_jm_fixed32_challenge_adapter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import base challenge adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    base = _load_base_adapter()
    original_load_runtime = base.load_runtime

    def load_runtime(bundle_root: Path, loop: Any) -> Any:
        # Importing the golden driver prepends its reviewed torchao vendor
        # before Transformers is imported. The base loader reuses this cached
        # module, so this only fixes initialization order.
        base._load_golden_driver(bundle_root)
        import alpamayo15_runtime.adaptive_model as adaptive_model
        import alpamayo15_runtime.adaptive_service as adaptive_service
        from jm_b858q3_runtime import B858Q3RouteAdaptiveModel
        from route_nav.adapters import navigating_service_class

        original_model = adaptive_model.AdaptivePrequantizedW8AlpamayoModel
        original_service = adaptive_service.AdaptiveCachingEgoDriverService
        routed_service = navigating_service_class(original_service)
        adaptive_model.AdaptivePrequantizedW8AlpamayoModel = B858Q3RouteAdaptiveModel
        adaptive_service.AdaptiveCachingEgoDriverService = routed_service
        try:
            return original_load_runtime(bundle_root, loop)
        finally:
            adaptive_model.AdaptivePrequantizedW8AlpamayoModel = original_model
            adaptive_service.AdaptiveCachingEgoDriverService = original_service

    base.load_runtime = load_runtime
    base.main()


if __name__ == "__main__":
    main()
