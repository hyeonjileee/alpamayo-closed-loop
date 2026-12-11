"""Offline build-time contract checks for the B858 Q3 overlay."""

from __future__ import annotations

import json
import os

from jm_b858q3_runtime.model import self_test
from route_nav import SessionNavigator
from route_nav.adapters import navigating_service_class


class _Base:
    pass


if __name__ == "__main__":
    if os.environ.get("JM_FIXED_CACHE_TICKS") != "32":
        raise RuntimeError("submission requires a fixed 32-tick temporal cache")
    routed = navigating_service_class(_Base)
    if routed.__mro__[1].__name__ != "RouteNavigationServiceMixin":
        raise RuntimeError("route service MRO is invalid")
    del SessionNavigator
    print(json.dumps(self_test(), indent=2, sort_keys=True))
