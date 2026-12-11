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
    if maneuver.phase is ManeuverPhase.PASSED:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "onset_passed")

    remaining = maneuver.remaining_distance_m
    distance_known = remaining is not None and math.isfinite(remaining)
    if maneuver.phase is ManeuverPhase.EXECUTING or (distance_known and remaining <= 0.0):
        return _format_executing(maneuver, config)
    if not distance_known:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "distance_unavailable")
    if remaining > config.announce_max_m:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "beyond_announce_range")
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


def _format_executing(
    maneuver: ManeuverSnapshot,
    config: RouteNavConfig,
) -> FormattedNavigation:
    """Past the onset: keep the minimum-distance announcement until the given
    share of the heading change is made.  The recorded-path oracle that made
    the Q3 training prompts stops at a median 46 % of the turn (1,827
    GT-follow scenes, 10-18); stopping at the onset instead dropped the
    prompt while cars still waited at the stop line."""

    done = maneuver.turn_done_fraction
    if done is None or not math.isfinite(done):
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "onset_passed")
    if done >= config.executing_hold_fraction:
        return FormattedNavigation(CONTINUE_STRAIGHT, None, "turn_completed")
    display_distance = math.ceil(config.announce_min_m)
    nav_text = f"Turn {maneuver.direction.value} in {display_distance}m"
    return FormattedNavigation(nav_text, display_distance, "executing_hold")
