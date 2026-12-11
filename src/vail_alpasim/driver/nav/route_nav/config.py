# SPDX-License-Identifier: Apache-2.0

"""Configuration for route-to-navigation conversion.

The core package deliberately does not read environment variables.  Service
adapters may construct this dataclass from their own configuration source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CHALLENGE_ROUTE_LOOKAHEAD_M = 80.0
CHALLENGE_ROUTE_WAYPOINTS = 20
CHALLENGE_ROUTE_START_OFFSET_M = 40.0
CHALLENGE_ROUTE_SPACING_M = CHALLENGE_ROUTE_LOOKAHEAD_M / (
    CHALLENGE_ROUTE_WAYPOINTS - 1
)
CHALLENGE_FIRST_WAYPOINT_STATION_M = (
    math.ceil(CHALLENGE_ROUTE_START_OFFSET_M / CHALLENGE_ROUTE_SPACING_M)
    * CHALLENGE_ROUTE_SPACING_M
)


@dataclass(frozen=True)
class RouteNavConfig:
    """Validated knobs shared by the detector, tracker, and formatter."""

    # Input/preprocessing.
    first_waypoint_station_m: float = CHALLENGE_FIRST_WAYPOINT_STATION_M
    duplicate_epsilon_m: float = 0.05
    maximum_segment_length_m: float = 6.0
    resample_interval_m: float = 1.0
    tangent_half_window_m: float = 1.5

    # Maneuver detection.  ``heading_window_m`` is the full s-5 .. s+5 span.
    heading_window_m: float = 10.0
    turn_threshold_deg: float = 30.0
    candidate_merge_gap_m: float = 2.0
    minimum_heading_coherence: float = 0.65
    onset_progress_fraction: float = 0.10
    midpoint_progress_fraction: float = 0.50
    exit_progress_fraction: float = 0.90
    onset_min_heading_deg: float = 3.0
    onset_max_heading_deg: float = 8.0
    anchor_persistence_m: float = 2.0

    # Cross-observation tracking and distance estimation.
    maneuver_match_radius_m: float = 8.0
    route_alignment_max_lateral_m: float = 1.5
    route_alignment_max_heading_deg: float = 20.0
    route_alignment_min_inliers: int = 3
    route_alignment_min_span_m: float = 8.0
    route_alignment_offset_tolerance_m: float = 2.0
    pass_margin_m: float = 2.0
    anchor_update_alpha: float = 0.25
    maximum_anchor_updates: int = 3
    maximum_measurement_jump_m: float = 15.0
    maximum_odometry_step_m: float = 25.0
    maximum_events: int = 8
    maximum_pose_history: int = 4096
    maximum_route_history: int = 128

    # Alpamayo prompt policy.
    announce_min_m: float = 5.0
    announce_max_m: float = 40.0
    hold_minimum_before_onset: bool = True

    # Start-of-route blind zone (see blindzone.py): the challenge route begins
    # ~42 m ahead, so a junction turn inside that gap is absent from the route
    # polyline.  The gap is rebuilt from the ego pose, the first waypoint and
    # the known along-route distance, and prepended to every route.
    blind_zone_reconstruction: bool = True
    blind_zone_min_turn_deg: float = 60.0
    blind_zone_max_turn_deg: float = 150.0
    blind_zone_min_radius_m: float = 4.0
    blind_zone_default_radius_m: float = 8.0

    # Once the onset is passed the prompt keeps announcing the turn until the
    # ego has made this share of the maneuver's heading change, as the
    # recorded-path oracle of the Q3 training prompts does (median 46 %).  The
    # earlier policy switched to "Continue straight" at the onset itself.
    executing_hold_fraction: float = 0.45

    # A turn the detector finds in the route must also show on long chords:
    # the heading of the route over ``turn_chord_length_m`` after the turn
    # must differ from the heading before it (or from the ego heading when the
    # turn starts at the route start) by ``turn_chord_min_deg`` in the turn
    # direction.  A waypoint that jumps to the next lane centre, or a zigzag
    # of the first waypoints, swings the 1.5 m tangents by 30-60 deg but not
    # the chords (10-20, GT-follow packs).
    turn_chord_check: bool = True  # v6b, the default since 10-20 23:5x (D212, D213)
    turn_chord_length_m: float = 10.0
    turn_chord_min_deg: float = 25.0

    def __post_init__(self) -> None:
        positive = {
            "turn_chord_length_m": self.turn_chord_length_m,
            "turn_chord_min_deg": self.turn_chord_min_deg,
            "blind_zone_min_turn_deg": self.blind_zone_min_turn_deg,
            "blind_zone_max_turn_deg": self.blind_zone_max_turn_deg,
            "blind_zone_min_radius_m": self.blind_zone_min_radius_m,
            "blind_zone_default_radius_m": self.blind_zone_default_radius_m,
            "duplicate_epsilon_m": self.duplicate_epsilon_m,
            "maximum_segment_length_m": self.maximum_segment_length_m,
            "resample_interval_m": self.resample_interval_m,
            "tangent_half_window_m": self.tangent_half_window_m,
            "heading_window_m": self.heading_window_m,
            "turn_threshold_deg": self.turn_threshold_deg,
            "maneuver_match_radius_m": self.maneuver_match_radius_m,
            "route_alignment_max_lateral_m": self.route_alignment_max_lateral_m,
            "route_alignment_max_heading_deg": self.route_alignment_max_heading_deg,
            "route_alignment_min_span_m": self.route_alignment_min_span_m,
            "route_alignment_offset_tolerance_m": self.route_alignment_offset_tolerance_m,
            "pass_margin_m": self.pass_margin_m,
            "maximum_measurement_jump_m": self.maximum_measurement_jump_m,
            "maximum_odometry_step_m": self.maximum_odometry_step_m,
            "announce_min_m": self.announce_min_m,
            "announce_max_m": self.announce_max_m,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if not math.isfinite(self.first_waypoint_station_m):
            raise ValueError("first_waypoint_station_m must be finite")
        if self.first_waypoint_station_m < 0.0:
            raise ValueError("first_waypoint_station_m must not be negative")
        if self.announce_min_m >= self.announce_max_m:
            raise ValueError("announce_min_m must be smaller than announce_max_m")
        if not 0.0 < self.executing_hold_fraction <= 1.0:
            raise ValueError("executing_hold_fraction must be in (0, 1]")
        if self.blind_zone_min_turn_deg >= self.blind_zone_max_turn_deg:
            raise ValueError(
                "blind_zone_min_turn_deg must be smaller than blind_zone_max_turn_deg"
            )
        if not 0.0 < self.minimum_heading_coherence <= 1.0:
            raise ValueError("minimum_heading_coherence must be in (0, 1]")
        progress = (
            self.onset_progress_fraction,
            self.midpoint_progress_fraction,
            self.exit_progress_fraction,
        )
        if not 0.0 < progress[0] < progress[1] < progress[2] < 1.0:
            raise ValueError("anchor progress fractions must increase within (0, 1)")
        if not 0.0 < self.anchor_update_alpha <= 1.0:
            raise ValueError("anchor_update_alpha must be in (0, 1]")
        if self.maximum_events < 1:
            raise ValueError("maximum_events must be positive")
        if self.maximum_anchor_updates < 0:
            raise ValueError("maximum_anchor_updates must not be negative")
        if self.route_alignment_min_inliers < 2:
            raise ValueError("route_alignment_min_inliers must be at least two")
        if self.maximum_pose_history < 2:
            raise ValueError("maximum_pose_history must be at least two")
        if self.maximum_route_history < 1:
            raise ValueError("maximum_route_history must be positive")
