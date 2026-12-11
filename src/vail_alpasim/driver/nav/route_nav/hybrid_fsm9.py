#!/usr/bin/env python3
"""nav-hybrid = fsm9 + the one v6b strength that survived testing: a U-turn ahead at the start of the rollout.

Built from nav_fsm9.py (a colleague's tracker; sha256 bdbb91198b039ba5..., unchanged copy nav_fsm9_original.py next to
this file). Every change is marked "HYBRID"; everything else is fsm9 as written, with the same interface
(Fsm9Nav().update(x, y, yaw, route_rig) -> (NavState, text)).

HYBRID, on by default
  hyb_uturn_blind   the session's first route message points back at the ego (first segment >= 150 deg off the ego
                    heading): announce a U-turn toward the side of its first waypoint, onset from a half circle of
                    radius |y0|/2 that ends at the first waypoint 42.1 m along the route; keep that state until the
                    ego has turned. fsm9 alone says "Continue straight" there (302c5c99: v6b announced it).
                    Changes the text of exactly one scene in each of P4b 441, 0924 N=16 and 240 DAgger scenes.
HYBRID, available but OFF (tested 10-21 and rejected; numbers in README.md)
  hyb_sharp_window_m/hyb_sharp_deg (v6b's 30 deg in 10 m), hyb_min_coherence (v6b's 0.65), hyb_chord_min_deg (v6b's
  25 deg chord check), hyb_escape_total_deg, hyb_sharp_below_deg (with min_total_deg 30: v6b's 30 deg turns)
  -- each lost more junction-turn announcements than it removed phantoms, against a map-based truth on three sets.

nav-fsm9: navigation text ("Turn left in 23m" / "Continue straight") from the AlpaSim route messages and the ego pose.

Single-file build of experiments/2026-10_navigation/nav/tracker_fsm9.py and everything it inherits (path.py, state.py,
tracker_fsm.py .. tracker_fsm8.py), with the default fsm9 configuration. Needs only numpy. Pure logic: no gRPC, no model.

How it is used in the driver (jm_post/entrypoint.py, A15_JM_NAV=fsm9)
---------------------------------------------------------------------
    nav = Fsm9Nav()                                     # one per rollout (session)
    # at every Drive call:
    state, text = nav.update(x, y, yaw, route_rig)      # -> NavState, "Turn right in 17m" | "Continue straight"
    prompt_navigation_text = text

- (x, y, yaw): the newest ego pose in any fixed planar frame (e.g. the pose of the last driver_ego_trajectory entry;
  yaw in radians, from the quaternion: atan2(2(wz + xy), 1 - 2(y^2 + z^2))).
- route_rig: the (N, 2) waypoints of the route message whose timestamp equals that pose's timestamp, in the rig frame
  (ego at the origin, heading +x), as the challenge's submit_route delivers them. None when no message has that
  timestamp. NaN rows are ignored. The challenge route starts about 42 m ahead of the ego.
- The tracker remembers the route in world coordinates across ticks; feed it every tick in time order.
- When the text's direction changes (straight -> left, left -> right ...), the driver discards its cached plan and
  runs the model at once; the texts are what the image's own route_nav vocabulary uses (5..40 m, three forms).

What the state machine does (short): route messages are appended to one growing world-frame path ("memory"); turns on
that path are heading changes of 30 degrees within 20 m whose whole change is at least 45 degrees, measured from the
start of a gentle lead-in, with lane jogs, S-shapes and under-measured or split bends handled (fsm3, fsm7, fsm8);
the ego's station on the path gives the distance to the turn onset ("in N m"); in the turn the text holds "in 5m" until
the ego has made 75 % of the heading change and points along the exit; before the ego reaches the memory (the first
42 m) a corner is guessed from the first message's first segment, and turns already in the memory are announced at
their distance (fsm4); a remembered turn that the memory no longer shows for 30 ticks is forgotten (fsm9).
U-turn handling of fsm2 is off, as in fsm9's default.

Command line
------------
    python nav_fsm9.py                    runs a small self-test (a straight road with a right turn)
    python nav_fsm9.py ticks.jsonl        replays ticks: one JSON object per line, {"x":..,"y":..,"yaw":..,"route": [[x,y],..] | null}
                                          and prints the text per tick
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass

import numpy as np

# ----------------------------------------------------------------------------------------------- path geometry (path.py)

STEP_M = 1.0
SMOOTH_HALF_M = 2.5  # heading = chord direction over +-2.5 m
WINDOW_M = 20.0  # a turn is a heading change over this span ...
TURN_DEG = 30.0  # ... of at least this much
MERGE_GAP_M = 5.0
ONSET_FRAC, EXIT_FRAC = 0.10, 0.80  # in_turn = 10..80 % of the heading change
LOOKAHEAD_M = 80.0


@dataclass(frozen=True)
class Path:
    xy: np.ndarray  # (M, 2) points at 1 m stations
    s: np.ndarray  # (M,) stations, s[0] = 0
    heading: np.ndarray  # (M,) unwrapped, rad

    @property
    def length(self) -> float:
        return float(self.s[-1])


@dataclass
class TurnEvent:
    direction: str  # "left" | "right"
    onset_s: float  # heading change reaches 10 %
    exit_s: float  # heading change reaches 80 %
    total_rad: float  # signed, + is left
    pre_heading: float
    post_heading: float


def resample(points: np.ndarray, step_m: float = STEP_M) -> Path | None:
    points = np.asarray(points, dtype=np.float64)[:, :2]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 2:
        return None
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-3])
    points = points[keep]
    if len(points) < 2:
        return None
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if arc[-1] < 2 * step_m:
        return None
    s = np.arange(0.0, arc[-1] + 1e-9, step_m)
    xy = np.stack([np.interp(s, arc, points[:, 0]), np.interp(s, arc, points[:, 1])], axis=1)
    lo = np.clip(s - SMOOTH_HALF_M, 0.0, s[-1])
    hi = np.clip(s + SMOOTH_HALF_M, 0.0, s[-1])
    d = np.stack([np.interp(hi, s, xy[:, 0]) - np.interp(lo, s, xy[:, 0]), np.interp(hi, s, xy[:, 1]) - np.interp(lo, s, xy[:, 1])], axis=1)
    return Path(xy=xy, s=s, heading=np.unwrap(np.arctan2(d[:, 1], d[:, 0])))


def find_turns(path: Path, turn_deg: float = TURN_DEG, window_m: float = WINDOW_M) -> list[TurnEvent]:
    """Turn events in path order. A turn that is only partly on the path counts once its visible heading change
    reaches ``turn_deg``."""
    s, heading = path.s, path.heading
    half = window_m / 2.0
    before = np.interp(np.clip(s - half, 0.0, s[-1]), s, heading)
    after = np.interp(np.clip(s + half, 0.0, s[-1]), s, heading)
    delta = after - before
    hit = np.abs(delta) >= np.radians(turn_deg)
    events: list[TurnEvent] = []
    i = 0
    while i < len(s):
        if not hit[i]:
            i += 1
            continue
        sign = np.sign(delta[i])
        j = i
        while j + 1 < len(s) and (hit[j + 1] and np.sign(delta[j + 1]) == sign):
            j += 1
        k = j + 1  # bridge short gaps inside one manoeuvre
        while k < len(s) and s[k] - s[j] <= MERGE_GAP_M:
            if hit[k] and np.sign(delta[k]) == sign:
                j = k
                while j + 1 < len(s) and hit[j + 1] and np.sign(delta[j + 1]) == sign:
                    j += 1
                k = j
            k += 1
        a, b = max(0.0, s[i] - half), min(s[-1], s[j] + half)
        pre, post = float(np.interp(a, s, heading)), float(np.interp(b, s, heading))
        total = post - pre
        if abs(total) >= np.radians(turn_deg) and np.sign(total) == sign:
            inside = (s >= a) & (s <= b)
            progress = np.where(inside, sign * (heading - pre) / abs(total), np.nan)
            onset = _first_crossing(s, progress, ONSET_FRAC)
            exit_ = _first_crossing(s, progress, EXIT_FRAC)
            if onset is not None and exit_ is not None and exit_ > onset:
                events.append(TurnEvent("left" if sign > 0 else "right", onset, exit_, float(total), pre, post))
        i = j + 1
    return events


def _first_crossing(s: np.ndarray, progress: np.ndarray, level: float) -> float | None:
    idx = np.flatnonzero(np.nan_to_num(progress, nan=-1.0) >= level)
    return float(s[idx[0]]) if len(idx) else None


def project(path: Path, point: np.ndarray, near_s: float | None = None, window_m: float = 15.0) -> tuple[float, float]:
    """``(station, signed lateral offset)`` of ``point``; left of the path is positive. With ``near_s`` only stations
    within ``window_m`` of it are searched, which keeps the match from jumping where the path passes close to itself."""
    xy, s = path.xy, path.s
    lo, hi = 0, len(s) - 1
    if near_s is not None:
        lo = int(np.searchsorted(s, near_s - window_m, side="left"))
        hi = int(np.searchsorted(s, near_s + window_m, side="right")) - 1
        lo, hi = max(0, min(lo, len(s) - 2)), max(1, min(hi, len(s) - 1))
        if hi <= lo:
            lo, hi = max(0, hi - 1), hi
    a, b = xy[lo:hi], xy[lo + 1 : hi + 1]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", point - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
    foot = a + t[:, None] * ab
    dist = np.linalg.norm(foot - point, axis=1)
    k = int(np.argmin(dist))
    cross = ab[k, 0] * (point[1] - a[k, 1]) - ab[k, 1] * (point[0] - a[k, 0])
    return float(s[lo + k] + t[k] * (s[lo + k + 1] - s[lo + k])), float(np.sign(cross) * dist[k])


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def rig_to_world(xy_rig: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(xy_rig, dtype=np.float64)[:, :2] @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


# ----------------------------------------------------------------------------------------------- state and text (state.py)

UNKNOWN, STRAIGHT, APPROACH, IN_TURN = "unknown", "straight", "approach", "in_turn"
CONTINUE_STRAIGHT = "Continue straight"


@dataclass(frozen=True)
class NavState:
    state: str = UNKNOWN  # unknown | straight | approach | in_turn
    direction: str | None = None  # "left" | "right" for approach / in_turn
    distance_m: float | None = None  # to the turn onset, approach only
    note: str = ""  # why (diagnostics)
    maneuver: str = "turn"

    @property
    def semantic(self) -> str:
        """straight | left | right | unknown: what the state tells the driver to do next."""
        if self.state in (APPROACH, IN_TURN):
            return self.direction or UNKNOWN
        return self.state


def jm_text(nav: NavState) -> str:
    """The state in the image's navigation vocabulary (route_nav): "Turn left/right in N m" with N held within
    5..40 m (also while in the turn, as "in 5m"), otherwise "Continue straight"."""
    if nav.state == APPROACH and nav.distance_m is not None and nav.distance_m <= 40.0:
        n = min(40, max(5, int(nav.distance_m + 0.5)))
    elif nav.state == IN_TURN:
        n = 5
    else:
        return CONTINUE_STRAIGHT
    return f"Turn {nav.direction} in {n}m"


# ----------------------------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class Fsm9Config:
    # route memory (fsm)
    append_min_m: float = 1.0  # a route point extends the memory when this far past its end
    append_max_lateral_m: float = 3.0
    mismatch_lateral_m: float = 3.0  # route points this far off the memory do not belong to it
    mismatch_reset_after: int = 5  # consecutive mismatching messages before the memory restarts
    freeze_onset_within_m: float = 40.0  # the onset stops moving once the turn is this close
    match_radius_m: float = 15.0  # same turn seen again
    complete_progress: float = 0.75  # in_turn ends when the ego has made this much of the heading change ...
    complete_align_deg: float = 15.0  # ... and points along the exit direction
    complete_past_exit_m: float = 5.0  # or is this far past the exit on the path
    # the unseen first 42 m (fsm, fsm3, fsm9)
    infer_blind_zone: bool = True  # guess a turn inside the first 42 m from the first message
    blind_turn_deg: float = 30.0
    blind_turn_radius_m: float = 14.0  # fsm3: 14 m (fsm: 8 m)
    blind_straight_lateral_m: float = 3.0
    blind_mode: str = "fsm4"  # fsm4: announce memory turns before the ego reaches the memory | fsm3: first message only
    blind_mean_m: float = 15.0  # fsm9 chord veto on the guessed corner ...
    blind_chord_deg: float = 0.0  # ... 0 = off
    # turn geometry (fsm3)
    uturn_back_deg: float = 150.0  # turns this big keep the raw onset (no lead-in search)
    lead_kappa_deg_per_m: float = 0.4  # about a 150 m radius
    lead_gap_m: float = 3.0
    lead_max_back_m: float = 40.0
    lead_ref_m: float = 15.0
    lead_onset_deg: float = 5.0
    jog_after_m: float = 25.0
    jog_max_net_deg: float = 15.0
    jog_max_lateral_m: float = 8.0
    # which bends are turns (fsm7)
    min_total_deg: float = 45.0
    sharp_window_m: float = 20.0
    sharp_deg: float = 30.0
    min_coherence: float = 0.0
    confirm_ticks: int = 1
    # repairs (fsm8)
    merge_gap_m: float = 10.0  # same-direction bends closer than this are one turn
    keep_big_in_jog: bool = True  # a turn of min_total_deg or more survives a jog's stretch
    truthlike_total: bool = True  # total = max(window measure, 10 m-mean measure)
    mean_m: float = 10.0
    # stale events (fsm9)
    stale_ticks: int = 30
    # HYBRID: turn tests taken from the v6b route_nav detector (alpasim_jm/route_nav, 10-20), applied to every turn on
    # the memory after fsm9's own tests. 0 switches a test off. Turns whose whole heading change is at least
    # hyb_escape_total_deg skip the sharpness and coherence tests (wide junction turns), never the chord test.
    hyb_sharp_window_m: float = 0.0  # v6b: heading change over a 10 m window ...
    hyb_sharp_deg: float = 30.0  # ... of at least 30 deg somewhere in the turn
    hyb_min_coherence: float = 0.0  # v6b: |sum of heading increments| / sum of |increments| >= 0.65 in the turn
    hyb_chord_len_m: float = 10.0  # v6b turn_chord_check: chords of this length before the onset and after the exit ...
    hyb_chord_min_deg: float = 0.0  # ... differ by at least this in the turn direction (v6b: 25)
    hyb_escape_total_deg: float = 0.0
    hyb_sharp_below_deg: float = 0.0  # > 0: the sharpness test applies only to turns whose whole change is below this
    # HYBRID: a U-turn ahead at the start (v6b announces it from the route, fsm9 cannot: the first message points
    # back at the ego, so the corner construction has no solution and the ego already "projects" onto the memory)
    hyb_uturn_blind: bool = True
    hyb_uturn_min_deg: float = 150.0  # first segment of the first message at least this far from the ego heading
    hyb_first_station_m: float = math.ceil(40.0 / (80.0 / 19.0)) * (80.0 / 19.0)  # 42.1 m, the challenge's first waypoint


# ----------------------------------------------------------------------------------------------- turn list helpers


def lead_in_onset(path: Path, turn: TurnEvent, cfg: Fsm9Config) -> tuple[float, float]:
    """``(onset_s, heading before the turn)`` with the gentle lead-in of ``turn`` counted (fsm3)."""
    s, heading = path.s, path.heading
    sign = 1.0 if turn.total_rad > 0 else -1.0
    kappa = np.gradient(heading, s) if len(s) > 2 else np.zeros_like(s)
    kappa = np.convolve(kappa, np.ones(5) / 5.0, mode="same")
    i = int(np.clip(np.searchsorted(s, turn.onset_s), 0, len(s) - 1))
    start = j = i
    while j > 0 and s[i] - s[j - 1] <= cfg.lead_max_back_m:
        j -= 1
        if sign * kappa[j] >= np.radians(cfg.lead_kappa_deg_per_m):
            start = j
        elif s[start] - s[j] > cfg.lead_gap_m:
            break
    ref_lo = int(np.searchsorted(s, s[start] - cfg.lead_ref_m))
    pre = float(np.mean(heading[ref_lo : start + 1]))
    left = np.flatnonzero(sign * (heading[start : i + 1] - pre) >= np.radians(cfg.lead_onset_deg))
    onset = float(s[start + left[0]]) if len(left) else turn.onset_s
    return min(onset, turn.onset_s), pre


def is_lane_jog(path: Path, turn: TurnEvent, cfg: Fsm9Config) -> bool:
    """The path comes back to its old heading soon after ``turn``, a few metres to the side (fsm3)."""
    a, b = turn.onset_s - 5.0, turn.exit_s + cfg.jog_after_m
    if a < 0.0 or b > path.length:
        return False
    s, heading, xy = path.s, path.heading, path.xy
    h_a = float(np.interp(a, s, heading))
    h_b = float(np.mean(heading[(s >= b - 5.0) & (s <= b)]))
    d = np.array([np.interp(b, s, xy[:, 0]) - np.interp(a, s, xy[:, 0]), np.interp(b, s, xy[:, 1]) - np.interp(a, s, xy[:, 1])])
    lateral = abs(-np.sin(h_a) * d[0] + np.cos(h_a) * d[1])
    return abs(np.degrees(h_b - h_a)) <= cfg.jog_max_net_deg and lateral <= cfg.jog_max_lateral_m


def turn_ok(path: Path, turn: TurnEvent, cfg: Fsm9Config) -> bool:
    """fsm7: whole heading change at least min_total_deg; optionally coherent and sharp enough."""
    if abs(math.degrees(turn.total_rad)) < cfg.min_total_deg:
        return False
    s, h = path.s, path.heading
    lo, hi = max(0.0, turn.onset_s - 5.0), min(path.length, turn.exit_s + 5.0)
    inside = (s >= lo) & (s <= hi)
    if inside.sum() >= 3 and cfg.min_coherence > 0.0:
        inc = np.diff(h[inside])
        if abs(inc.sum()) / max(np.abs(inc).sum(), 1e-9) < cfg.min_coherence:
            return False
    if cfg.sharp_window_m < 20.0 or cfg.sharp_deg > 30.0:
        half = cfg.sharp_window_m / 2.0
        k = (s >= lo) & (s <= hi)
        if not k.any():
            return False
        before = np.interp(np.clip(s[k] - half, 0.0, s[-1]), s, h)
        after = np.interp(np.clip(s[k] + half, 0.0, s[-1]), s, h)
        if np.max(np.abs(after - before)) < math.radians(cfg.sharp_deg):
            return False
    return True


def hybrid_ok(path: Path, turn: TurnEvent, cfg: Fsm9Config) -> bool:
    """HYBRID: the v6b detector's tests on one memory turn (see Fsm9Config.hyb_*)."""
    s, h = path.s, path.heading
    sign = 1.0 if turn.total_rad > 0 else -1.0
    total_deg = abs(math.degrees(turn.total_rad))
    if cfg.hyb_chord_min_deg > 0.0:
        if turn.exit_s + 4.0 > path.length:
            return False  # too little route after the turn to judge yet: wait for a later message (as v6b)

        def chord(a: float, b: float) -> float:
            pa = np.array([np.interp(a, s, path.xy[:, 0]), np.interp(a, s, path.xy[:, 1])])
            pb = np.array([np.interp(b, s, path.xy[:, 0]), np.interp(b, s, path.xy[:, 1])])
            return math.atan2(pb[1] - pa[1], pb[0] - pa[0])
        out = chord(turn.exit_s, min(path.length, turn.exit_s + cfg.hyb_chord_len_m))
        inn = chord(max(0.0, turn.onset_s - cfg.hyb_chord_len_m), turn.onset_s) if turn.onset_s >= 4.0 else turn.pre_heading
        diff = wrap(out - inn)
        if abs(diff) < math.radians(150.0) and sign * diff < math.radians(cfg.hyb_chord_min_deg):
            return False
    if cfg.hyb_escape_total_deg > 0.0 and total_deg >= cfg.hyb_escape_total_deg:
        return True
    lo, hi = max(0.0, turn.onset_s - 5.0), min(path.length, turn.exit_s + 5.0)
    k = (s >= lo) & (s <= hi)
    if cfg.hyb_sharp_window_m > 0.0 and (cfg.hyb_sharp_below_deg <= 0.0 or total_deg < cfg.hyb_sharp_below_deg):
        if not k.any():
            return False
        half = cfg.hyb_sharp_window_m / 2.0
        before = np.interp(np.clip(s[k] - half, 0.0, s[-1]), s, h)
        after = np.interp(np.clip(s[k] + half, 0.0, s[-1]), s, h)
        if float(np.max(sign * (after - before))) < math.radians(cfg.hyb_sharp_deg):
            return False
    if cfg.hyb_min_coherence > 0.0 and k.sum() >= 3:
        inc = np.diff(h[k])
        if abs(float(inc.sum())) / max(float(np.abs(inc).sum()), 1e-9) < cfg.hyb_min_coherence:
            return False
    return True


def merge_same_sign(found: list[TurnEvent], gap_m: float) -> list[TurnEvent]:
    """fsm8: consecutive bends in the same direction closer than ``gap_m`` are one turn."""
    out: list[TurnEvent] = []
    for t in found:
        if out and out[-1].direction == t.direction and t.onset_s - out[-1].exit_s <= gap_m:
            p = out[-1]
            out[-1] = TurnEvent(p.direction, p.onset_s, t.exit_s, t.post_heading - p.pre_heading, p.pre_heading, t.post_heading)
        else:
            out.append(t)
    return out


def rescue_total(path: Path, t: TurnEvent, mean_m: float) -> TurnEvent:
    """fsm8: the total measured by 10 m means before/after, used when it is larger than the window measure."""
    s, h = path.s, path.heading
    before = h[(s >= t.onset_s - mean_m) & (s <= t.onset_s)]
    after = h[(s >= t.exit_s) & (s <= t.exit_s + mean_m)]
    if len(before) < 2 or len(after) < 2:
        return t
    pre, post = float(np.mean(before)), float(np.mean(after))
    total = post - pre
    if np.sign(total) == np.sign(t.total_rad) and abs(total) > abs(t.total_rad):
        return TurnEvent(t.direction, t.onset_s, t.exit_s, total, pre, post)
    return t


# ----------------------------------------------------------------------------------------------- the tracker


@dataclass
class _Event:
    direction: str
    onset_s: float
    exit_s: float
    total: float
    pre: float
    post: float
    frozen: bool = False
    entered: bool = False
    done: bool = False


class Fsm9Tracker:
    """States: unknown -> straight -> approach(left|right) -> in_turn(left|right) -> (complete) -> straight.
    ``unknown`` covers the stretch that no route message has shown yet."""

    def __init__(self, config: Fsm9Config | None = None) -> None:
        self.cfg = config or Fsm9Config()
        self.reset()

    def reset(self) -> None:
        self._points: list[np.ndarray] = []
        self._path: Path | None = None
        self._events: list[_Event] = []
        self._last_s: float | None = None
        self._mismatches = 0
        self._blind: dict | None = None  # turn guessed inside the unseen stretch
        self._blind_straight = False
        self._prev_xy: np.ndarray | None = None
        self._travelled = 0.0
        self.memory_resets = 0
        self.jogs_dropped = 0
        self._raw_key = None
        self._raw_count = 0
        self._stale: dict[int, int] = {}
        self.stale_dropped = 0

    # ------------------------------------------------------------------ update
    def update(self, x: float, y: float, yaw: float, route_rig: np.ndarray | None) -> NavState:
        """One tick: the ego pose (any fixed planar frame) and the route message of the same time (rig frame)."""
        state = self._update(x, y, yaw, route_rig)
        if self.cfg.confirm_ticks <= 1 or state.state not in (APPROACH, IN_TURN):
            self._raw_key, self._raw_count = None, 0
            return state
        key = state.direction
        self._raw_count = self._raw_count + 1 if key == self._raw_key else 1
        self._raw_key = key
        if self._raw_count >= self.cfg.confirm_ticks or state.state == IN_TURN:
            return state
        return NavState(STRAIGHT, note="unconfirmed")

    def _update(self, x: float, y: float, yaw: float, route_rig: np.ndarray | None) -> NavState:
        ego = np.array([x, y], dtype=np.float64)
        if self._prev_xy is not None:
            self._travelled += float(np.linalg.norm(ego - self._prev_xy))
        self._prev_xy = ego
        if route_rig is not None:
            route = np.asarray(route_rig, dtype=np.float64).reshape(-1, 2)
            route = route[np.isfinite(route).all(axis=1)]
            if len(route) >= 2:
                self._absorb(route, x, y, yaw)
        if self._path is None:
            return NavState(UNKNOWN, note="no_route")
        start, tangent = self._path.xy[0], self._path.xy[1] - self._path.xy[0]
        along = float(np.dot(ego - start, tangent / max(np.linalg.norm(tangent), 1e-9)))
        if self._blind is not None and self._blind.get("uturn") and not self._blind["done"]:
            return self._first_message_state(yaw)  # HYBRID: U-turn guessed at the start, not done yet
        if self._last_s is None and along < 0.0:
            return self._blind_state(-along, yaw)
        s, _ = project(self._path, ego, self._last_s)
        self._last_s = s
        self._blind = None
        self._refresh_events(s)
        return self._state(s, yaw)

    # ------------------------------------------------------------------ memory
    def _absorb(self, route_rig: np.ndarray, x: float, y: float, yaw: float) -> None:
        world = rig_to_world(route_rig, x, y, yaw)
        if not self._points:
            self._points = [p for p in world]
            self._rebuild()
            self._guess_blind_zone(route_rig)
            return
        path = self._path
        off = 0
        inside = 0
        for p in world:
            s, lateral = project(path, p, path.length, window_m=LOOKAHEAD_M)
            if 0.0 < s < path.length - 1e-6:
                inside += 1
                off += abs(lateral) > self.cfg.mismatch_lateral_m
        if inside >= 2 and off * 2 > inside:
            self._mismatches += 1
            if self._mismatches >= self.cfg.mismatch_reset_after:
                # The route moved (a different route, or the pose jumped): start over from this message.
                self.memory_resets += 1
                self._points, self._events, self._last_s, self._mismatches = [p for p in world], [], None, 0
                self._blind, self._blind_straight = None, False
                self._rebuild()
                self._guess_blind_zone(route_rig)
            return
        self._mismatches = 0
        grown = False
        for p in world:
            end = self._points[-1]
            tangent = end - self._points[-2]
            tangent = tangent / max(np.linalg.norm(tangent), 1e-9)
            rel = p - end
            ahead = float(np.dot(rel, tangent))
            lateral = float(abs(tangent[0] * rel[1] - tangent[1] * rel[0]))
            if ahead >= self.cfg.append_min_m and lateral <= max(self.cfg.append_max_lateral_m, ahead):
                self._points.append(p)
                grown = True
        if grown:
            self._rebuild()

    def _rebuild(self) -> None:
        self._path = resample(np.array(self._points)) if len(self._points) >= 2 else None

    # ------------------------------------------------------------------ blind zone (the unseen first 42 m)
    def _guess_blind_zone(self, route_rig: np.ndarray) -> None:
        """What the first message says about the stretch before it (rig frame: ego at origin, heading +x)."""
        self._blind, self._blind_straight = None, False
        cfg = self.cfg
        if not cfg.infer_blind_zone or len(route_rig) < 2:
            return
        pts = np.asarray(route_rig, dtype=np.float64)
        p0, p1 = pts[0], pts[1]
        heading = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))  # the message's first segment
        if (cfg.hyb_uturn_blind and self.memory_resets == 0  # the session's first message only, not after a reset
                and abs(heading) >= np.radians(cfg.hyb_uturn_min_deg) and abs(p0[1]) >= 2.0):
            # HYBRID: the route goes ahead to an apex, turns back over a half circle of radius |y0|/2 and returns to
            # its first waypoint, which lies hyb_first_station_m along it: apex = (station - pi r + x0) / 2.
            r = abs(float(p0[1])) / 2.0
            apex = (cfg.hyb_first_station_m - np.pi * r + float(p0[0])) / 2.0
            onset = max(0.0, apex - r)
            self._blind = {"direction": "left" if p0[1] > 0 else "right", "onset_at": self._travelled + onset,
                           "total": float(np.copysign(np.pi, p0[1])), "yaw0": None, "entered": False, "done": False,
                           "uturn": True}
            return
        if abs(heading) < np.radians(cfg.blind_turn_deg):
            self._blind_straight = abs(p0[1]) <= cfg.blind_straight_lateral_m
            return
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        k = int(min(max(1, np.searchsorted(along, cfg.blind_mean_m)), len(pts) - 1))
        chord = float(np.arctan2(pts[k][1] - p0[1], pts[k][0] - p0[0]))
        if cfg.blind_chord_deg > 0.0 and (abs(chord) < np.radians(cfg.blind_chord_deg) or np.sign(chord) != np.sign(heading)):
            return  # the first segment turned, the message as a whole did not: no corner
        # Corner = where the ego's heading line meets the route's line through its first point.
        u = -p0[1] / np.sin(heading)
        corner_x = float(p0[0] + u * np.cos(heading))
        if not 0.0 < corner_x < 60.0:
            return
        onset = max(0.0, corner_x - cfg.blind_turn_radius_m * np.tan(abs(heading) / 2.0))
        self._blind = {"direction": "left" if heading > 0 else "right", "onset_at": self._travelled + onset,
                       "total": heading, "yaw0": None, "entered": False, "done": False}

    def _blind_state(self, to_memory_m: float, yaw: float) -> NavState:
        if self.cfg.blind_mode == "fsm4":  # turns already in the memory are announced at their distance
            blind = self._blind
            if (blind is None or blind["done"]) and self._path is not None:
                s = -to_memory_m  # the ego's station on the memory, negative before its start
                self._refresh_events(s)
                state = self._state(s, yaw)
                if state.state == APPROACH:
                    return NavState(APPROACH, state.direction, state.distance_m)
        return self._first_message_state(yaw)

    def _first_message_state(self, yaw: float) -> NavState:
        blind = self._blind
        if blind is None:
            if self._blind_straight:
                return NavState(STRAIGHT, note="blind_zone_straight")
            return NavState(UNKNOWN, note="blind_zone")
        if blind["yaw0"] is None:
            blind["yaw0"] = yaw
        if blind["done"]:
            return NavState(STRAIGHT, note="blind_zone_turn_done")
        remaining = blind["onset_at"] - self._travelled
        if not blind["entered"] and remaining > 0.0:
            return NavState(APPROACH, blind["direction"], remaining, "blind_zone_guess")
        blind["entered"] = True
        progress = np.sign(blind["total"]) * wrap(yaw - blind["yaw0"]) / abs(blind["total"])
        if progress >= self.cfg.complete_progress and abs(wrap(yaw - blind["yaw0"] - blind["total"])) < np.radians(self.cfg.complete_align_deg):
            blind["done"] = True
            return NavState(STRAIGHT, note="blind_zone_turn_done")
        return NavState(IN_TURN, blind["direction"], note="blind_zone_guess")

    # ------------------------------------------------------------------ turns on the memory
    def _turns(self) -> tuple[list[TurnEvent], list[tuple[float, float]]]:
        """(turns, stretches taken by lane jogs): fsm8's list, filtered by the fsm7 rules."""
        path, cfg = self._path, self.cfg
        found = merge_same_sign(find_turns(path), cfg.merge_gap_m) if cfg.merge_gap_m > 0 else find_turns(path)
        if cfg.truthlike_total:
            found = [rescue_total(path, t, cfg.mean_m) for t in found]
        jog = [is_lane_jog(path, t, cfg) for t in found]
        spans = [(t.onset_s - 5.0, t.exit_s + cfg.jog_after_m - 5.0) for t, j in zip(found, jog) if j]
        out = []
        for turn, is_jog in zip(found, jog):
            if is_jog:
                continue
            if any(lo <= turn.onset_s <= hi for lo, hi in spans) and not (cfg.keep_big_in_jog and abs(math.degrees(turn.total_rad)) >= cfg.min_total_deg):
                continue
            if abs(math.degrees(turn.total_rad)) < cfg.uturn_back_deg:
                onset, pre = lead_in_onset(path, turn, cfg)
                turn = TurnEvent(turn.direction, onset, turn.exit_s, turn.post_heading - pre, pre, turn.post_heading)
            out.append(turn)
        return [t for t in out if turn_ok(path, t, cfg) and hybrid_ok(path, t, cfg)], spans  # HYBRID: + hybrid_ok

    def _refresh_events(self, s: float) -> None:
        cfg = self.cfg
        found_turns, spans = self._turns()
        keep = [e for e in self._events if e.entered or not any(e.onset_s <= hi and e.exit_s >= lo for lo, hi in spans)]
        self.jogs_dropped += len(self._events) - len(keep)
        self._events = keep
        for found in found_turns:
            match = next(
                (e for e in self._events if e.direction == found.direction
                 and found.onset_s <= e.exit_s + cfg.match_radius_m and e.onset_s <= found.exit_s + cfg.match_radius_m),
                None,
            )
            if match is None:
                if found.exit_s > s:  # turns already behind the ego are not opened
                    self._events.append(_Event(found.direction, found.onset_s, found.exit_s, found.total_rad, found.pre_heading, found.post_heading))
                continue
            if match.done:
                continue
            if not match.frozen:
                match.onset_s, match.pre = found.onset_s, found.pre_heading
            match.exit_s, match.total, match.post = max(match.exit_s, found.exit_s), found.total_rad, found.post_heading
        self._events.sort(key=lambda e: e.onset_s)
        # fsm9: an event the turn list no longer matches for stale_ticks ticks in a row is forgotten
        found, _ = self._turns()
        for e in list(self._events):
            if e.entered or e.done:
                self._stale.pop(id(e), None)
                continue
            matched = any(f.direction == e.direction and f.onset_s <= e.exit_s + cfg.match_radius_m and e.onset_s <= f.exit_s + cfg.match_radius_m for f in found)
            if matched:
                self._stale[id(e)] = 0
                continue
            self._stale[id(e)] = self._stale.get(id(e), 0) + 1
            if self._stale[id(e)] >= cfg.stale_ticks:
                self._events.remove(e)
                self._stale.pop(id(e), None)
                self.stale_dropped += 1

    def _state(self, s: float, yaw: float) -> NavState:
        for event in self._events:
            if event.done:
                continue
            if event.entered or s >= event.onset_s:
                event.entered = event.frozen = True
                progress = np.sign(event.total) * wrap(yaw - event.pre) / abs(event.total)
                aligned = abs(wrap(yaw - event.post)) < np.radians(self.cfg.complete_align_deg)
                if (progress >= self.cfg.complete_progress and aligned) or s >= event.exit_s + self.cfg.complete_past_exit_m:
                    event.done = True
                    continue
                return NavState(IN_TURN, event.direction)
            distance = event.onset_s - s
            if distance <= self.cfg.freeze_onset_within_m:
                event.frozen = True
            if distance <= LOOKAHEAD_M:
                return NavState(APPROACH, event.direction, distance)
            break
        return NavState(STRAIGHT)


class Fsm9Nav:  # HYBRID: same interface as fsm9
    """Tracker plus the text, as the driver uses it: ``update(x, y, yaw, route_rig) -> (NavState, text)``."""

    def __init__(self, config: Fsm9Config | None = None) -> None:
        self.tracker = Fsm9Tracker(config)

    def update(self, x: float, y: float, yaw: float, route_rig: np.ndarray | None) -> tuple[NavState, str]:
        state = self.tracker.update(x, y, yaw, route_rig)
        return state, jm_text(state)


HybridNav = Fsm9Nav  # HYBRID: alias


# ----------------------------------------------------------------------------------------------- command line


def _self_test() -> None:
    """A straight road along +x with a 90 degree right turn at x = 120 m; the ego drives it at 1 m per tick.
    The route message shows the road from 42 m ahead to 122 m ahead (the challenge's window), in the rig frame."""
    road = [np.array([t, 0.0]) for t in np.arange(0.0, 120.0, 1.0)]
    road += [np.array([120.0 + 14.0 * math.sin(a), -14.0 * (1.0 - math.cos(a))]) for a in np.linspace(0.0, math.pi / 2, 22)]
    road += [np.array([134.0, -14.0 - t]) for t in np.arange(1.0, 150.0, 1.0)]
    road = np.array(road)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(road, axis=0), axis=1))])
    nav, last = Fsm9Nav(), None
    for s_ego in np.arange(0.0, 200.0, 1.0):
        x, y = np.interp(s_ego, arc, road[:, 0]), np.interp(s_ego, arc, road[:, 1])
        x2, y2 = np.interp(s_ego + 1.0, arc, road[:, 0]), np.interp(s_ego + 1.0, arc, road[:, 1])
        yaw = math.atan2(y2 - y, x2 - x)
        window = np.arange(s_ego + 42.1, s_ego + 122.1, 80.0 / 19.0)  # 20 waypoints as the challenge sends them
        world = np.stack([np.interp(window, arc, road[:, 0]), np.interp(window, arc, road[:, 1])], axis=1)
        c, sn = math.cos(yaw), math.sin(yaw)
        rig = (world - np.array([x, y])) @ np.array([[c, sn], [-sn, c]]).T
        state, text = nav.update(float(x), float(y), yaw, rig)
        if text != last:
            print(f"s = {s_ego:5.0f} m  {state.state:9s} {text}")
            last = text


def _replay(file: str) -> None:
    nav = Fsm9Nav()
    for line in open(file):
        if not line.strip():
            continue
        d = json.loads(line)
        route = None if d.get("route") is None else np.asarray(d["route"], dtype=np.float64).reshape(-1, 2)
        state, text = nav.update(float(d["x"]), float(d["y"]), float(d["yaw"]), route)
        print(json.dumps({"state": state.state, "direction": state.direction, "distance_m": state.distance_m, "note": state.note, "text": text}))


if __name__ == "__main__":
    _replay(sys.argv[1]) if len(sys.argv) > 1 else _self_test()
