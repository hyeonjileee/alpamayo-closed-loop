# Route navigation for Alpamayo 1.5

This package converts a timestamped future-route polyline into exactly one of:

```text
Continue straight
Turn left in {N}m
Turn right in {N}m
```

The geometry/tracking core is independent of gRPC and Alpamayo. The AlpaSim
adapter joins route and estimated ego-pose RPCs by exact timestamp, then keeps
one `SessionNavigator` per rollout session. The JM W8 Alpamayo 1.5 launcher
enables this adapter by default; set `JM_ROUTE_NAV_ENABLED=0` to retain the
straight-only prompt baseline.

## Challenge contract

The challenge route generator samples 20 stations over 80 m and removes the
first 40 m. Because the spacing is `80 / 19`, the first retained station is:

```text
ceil(40 / (80 / 19)) * (80 / 19) = 42.105263... m
```

That value, rather than Euclidean distance to the first waypoint, anchors the
countdown. Consecutive route snapshots are aligned through their overlapping
world/reference-frame polylines. Signed ego odometry is the explicit fallback
when overlap alignment is unavailable.

## Prompt policy

- More than 40 m before onset: `Continue straight`
- 5–40 m before onset: rounded-half-up turn distance
- Less than 5 m but still before onset: hold `Turn ... in 5m`
- After onset: `Continue straight`, while the event remains blocking until its
  detected exit plus the pass margin

All thresholds and buffer limits are in `RouteNavConfig`. The default onset is
the first persistent departure from the incoming heading by
`clip(10% of total turn, 3°, 8°)`.

## Core API

```python
from alpasim_jm.route_nav import Pose2D, RouteObservation, SessionNavigator

navigator = SessionNavigator()
navigator.submit_pose(pose_at_t)
navigator.submit_route(route_in_rig_at_t)
decision = navigator.snapshot(timestamp_us)
print(decision.nav_text)
```

Route and pose submission order does not matter. A route is processed only
after a pose with the same timestamp is available; missing or ambiguous state
falls back conservatively to `Continue straight`.

## Synthetic visual validation

Both renderers call the production `SessionNavigator` and save their MP4,
poster, and decision trace under the git-ignored `artifacts/route_nav_demo/`
directory:

```bash
PYTHONPATH=plugins/jm_driver MPLCONFIGDIR=/tmp/jm-route-nav-viz-mpl \
  .venv/bin/python plugins/jm_driver/tools/render_route_nav_demo.py

PYTHONPATH=plugins/jm_driver MPLCONFIGDIR=/tmp/jm-route-nav-viz-mpl \
  .venv/bin/python plugins/jm_driver/tools/render_route_nav_complex_demo.py

PYTHONPATH=plugins/jm_driver MPLCONFIGDIR=/tmp/jm-route-nav-viz-mpl \
  .venv/bin/python plugins/jm_driver/tools/render_route_nav_explainer.py
```

The complex route contains four alternating maneuvers. It also exercises the
case where a later turn is detected and queued while the nearer turn remains
the active prompt. The explainer renderer creates a Korean, report-ready PNG
covering the challenge blind zone, detection anchors, persistent station
tracking, and prompt policy.
