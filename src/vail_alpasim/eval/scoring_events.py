"""When a rollout failed, by the same rule the scorer uses (src/eval aggregation DEFAULT_MODIFIERS).

The scorer
  1. drops timesteps before the first `eval_relevant > 0`,
  2. drops timesteps after the first `collision_any > 0 or offroad > 0` (that step is kept),
     so ANY collision, including a non-at-fault `collision_rear`, ends the evaluation,
  3. drops timesteps after the first `dist_to_gt_trajectory >= max_dist_to_gt_trajectory`
     (eval-config `aggregation_modifiers`, 4 m in the ec2 preset; that step is kept),
  4. fails the scene if a kept step has collision_at_fault (= collision_front or
     collision_lateral), offroad or left_corridor_laterally.

Reading the raw metric flags without 1-3 marks failures the score never counted
(e.g. a front collision after the ego was already rear-ended).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

FAIL_ORDER = ("collision_at_fault", "offroad", "left_corridor_laterally")


def max_dist_m(metrics_parquet: Path, default: float = 4.0) -> float:
    cfg = Path(metrics_parquet).parents[3] / "eval-config.yaml"
    if cfg.exists():
        m = re.search(r"max_dist_to_gt_trajectory:\s*([\d.]+)", cfg.read_text())
        if m:
            return float(m.group(1))
    return default


def official_events(metrics_parquet: Path) -> dict:
    """Return frame indices / timestamps of the scored failure and of the evaluation stop.

    Keys: t0_us, fail (name or None), fail_idx, fail_us, stop (reason or None), stop_idx, stop_us.
    Indices are positions in the per-step metric series (= video frame at 10 Hz).
    """
    d = pd.read_parquet(metrics_parquet)
    wide = d.pivot_table(index="timestamps_us", columns="name", values="values",
                         aggfunc="first").sort_index()
    ts = wide.index.to_numpy(dtype=np.int64)

    def col(name: str) -> np.ndarray:
        return (wide[name].fillna(0).to_numpy() > 0) if name in wide else np.zeros(len(ts), bool)

    out = {"t0_us": int(ts[0]), "fail": None, "fail_idx": None, "fail_us": None,
           "stop": None, "stop_idx": None, "stop_us": None}
    rel = np.flatnonzero(col("eval_relevant"))
    if not rel.size:
        return out
    start = int(rel[0])
    stops = np.flatnonzero((col("collision_any") | col("offroad"))[start:])
    end = len(ts) - 1 if not stops.size else start + int(stops[0])
    stop_reason = None
    if stops.size:
        stop_reason = "offroad" if col("offroad")[end] else next(
            (n for n in ("collision_front", "collision_lateral", "collision_rear")
             if col(n)[end]), "collision_any")
    if "dist_to_gt_trajectory" in wide:
        far = wide["dist_to_gt_trajectory"].fillna(0).to_numpy() >= max_dist_m(metrics_parquet)
        hit = np.flatnonzero(far[start:end + 1])
        if hit.size and (start + int(hit[0]) < end or stop_reason is None):
            end = start + int(hit[0])
            stop_reason = "dist_to_gt_trajectory"
    flags = {"collision_at_fault": col("collision_front") | col("collision_lateral"),
             "offroad": col("offroad"),
             "left_corridor_laterally": col("left_corridor_laterally")}
    best = None
    for name in FAIL_ORDER:
        hit = np.flatnonzero(flags[name][start:end + 1])
        if hit.size and (best is None or start + hit[0] < best[1]):
            best = (name, start + int(hit[0]))
    if best:
        out.update(fail=best[0], fail_idx=best[1], fail_us=int(ts[best[1]]))
    if stop_reason:
        out.update(stop=stop_reason, stop_idx=end, stop_us=int(ts[end]))
    return out
