# SPDX-License-Identifier: Apache-2.0

"""Pure formatting policy for Alpamayo navigation prompts."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import RouteNavConfig
from .types import ManeuverPhase, ManeuverSnapshot

CONTINUE_STRAIGHT = "Continue straight"


@dataclass(frozen=True)
class FormattedNavigation:
    nav_text: str
    display_distance_m: int | None
    reason: str


def round_half_up(value: float) -> int:
    """Round a non-negative distance without Python's ties-to-even behavior."""

    if not math.isfinite(value) or value < 0.0:
        raise ValueError("distance must be finite and non-negative")
    return math.floor(value + 0.5)


def format_navigation(
    maneuver: ManeuverSnapshot | None,
    config: RouteNavConfig,
) -> FormattedNavigation:
    """Return one of the three exact prompt forms accepted by Alpamayo."""

    if maneuver is None:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "no_active_maneuver")
    if maneuver.phase in {ManeuverPhase.EXECUTING, ManeuverPhase.PASSED}:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "onset_passed")

    remaining = maneuver.remaining_distance_m
    if remaining is None or not math.isfinite(remaining):
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "distance_unavailable")
    if remaining > config.announce_max_m:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "beyond_announce_range")
    if remaining <= 0.0:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "onset_passed")
    if remaining < config.announce_min_m and not config.hold_minimum_before_onset:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "below_announce_range")

    rounded = round_half_up(remaining)
    display_distance = min(
        math.floor(config.announce_max_m),
        max(math.ceil(config.announce_min_m), rounded),
    )
    nav_text = f"Turn {maneuver.direction.value} in {display_distance}m"
    reason = (
        "minimum_distance_hold"
        if remaining < config.announce_min_m
        else "turn_approach"
    )
    return FormattedNavigation(nav_text, display_distance, reason)
