#!/usr/bin/env python3
"""DAgger: read a closed-loop rollout and score any ego trajectory with the official AlpaSim eval code.

Nothing here re-implements the scorer. It loads the rollout's ASL through eval.accumulator (the same path as
eval.asl_loader), swaps in a different EGO trajectory when asked, runs the official scorers, and aggregates
with the official rules (eval/aggregation: main.py corridor cut, processing.DEFAULT_MODIFIERS, scene_score).

Checked 10-08: re-evaluating a logged rollout reproduces its metrics.parquet exactly (4,184/4,184 rows, max
abs diff 0.0). `outcome()` is checked against the chunk-manifest results of the pre-SFT closed-loop runs
(see __main__).

Frames: the ASL "local" frame. Rig poses are what the controller and the driver use; the eval code keeps
actor trajectories (EGO included) at the AABB centre (rig @ ego_coords_rig_to_aabb_center).

Run with the AlpaSim venv: <ALPASIM_ROOT>/.venv/bin/python
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import functools
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from alpasim_utils.artifact import Artifact
from alpasim_utils.geometry import Pose, Trajectory
from alpasim_utils.logs import async_read_pb_log
from eval.accumulator import EvalDataAccumulator
from eval.aggregation.scene_score import score_rollout
from eval.data import SimulationResult
from eval.schema import EvalConfig
from eval.scorers.base import ScorerGroup
from eval.scorers.collision import CollisionScorer
from eval.scorers.ground_truth import GroundTruthScorer
from eval.scorers.offroad import OffRoadScorer

SCENES_CSV = "<HOME>/jm/SFT/scenes/scenes.csv"
TICK_US = 100_000


@functools.lru_cache(maxsize=None)
def usdz_of(scene_id: str) -> str:
    return str(pd.read_csv(SCENES_CSV).set_index("scene_id").usdz[scene_id])


@functools.lru_cache(maxsize=8)
def eval_cfg(run_dir: str) -> EvalConfig:
    return OmegaConf.merge(EvalConfig, OmegaConf.load(f"{run_dir}/eval-config.yaml"))


def find_asl(run_roots: list[str], scene_id: str) -> str | None:
    """Rollout ASL of a scene; later roots win (reruns override, like the pipeline)."""
    hit = None
    for root in run_roots:
        c = sorted(glob.glob(f"{root}/c*/rollouts/{scene_id}/*/rollout.asl"))
        if c:
            hit = c[-1]
    return hit


@dataclasses.dataclass
class Rollout:
    asl: str
    run_dir: str
    scene_id: str
    rollout_id: str
    cfg: EvalConfig
    inp: object                      # eval.data.ScenarioEvalInput (cameras dropped)
    driver: dict                     # now_us -> DriveResponse proto (raw, rig poses in local frame)
    csv: pd.DataFrame | None         # controller log (vehicle state per tick), None if missing

    @property
    def rig_to_aabb(self) -> Pose:
        return self.inp.ego_coords_rig_to_aabb_center

    def ego_rig(self) -> Trajectory:
        ego, _ = self.inp.actor_trajectories["EGO"]
        return ego.transform(self.rig_to_aabb.inverse(), is_relative=True)

    def gt_rig(self) -> Trajectory:
        # the eval input keeps the recorded GT at the AABB centre (checked 10-08: during force-GT it equals the
        # EGO AABB trajectory, 1.45 m ahead of the controller's rig pose), so convert it back to rig poses
        return self.inp.ego_recorded_ground_truth_trajectory.transform(self.rig_to_aabb.inverse(), is_relative=True)

    def with_ego(self, ego_rig: Trajectory):
        """A copy of the eval input whose EGO follows `ego_rig` (local frame, rig poses)."""
        inp = copy.copy(self.inp)
        acts = dict(inp.actor_trajectories)
        _, dims = acts["EGO"]
        acts["EGO"] = (ego_rig.transform(self.rig_to_aabb, is_relative=True), dims)
        inp.actor_trajectories = acts
        return inp


def load_rollout(asl: str, run_dir: str | None = None, with_map: bool = True) -> Rollout:
    run_dir = run_dir or str(Path(asl).parents[3])
    cfg = eval_cfg(run_dir)
    acc = EvalDataAccumulator(cfg=cfg)

    async def _read():
        async for m in async_read_pb_log(asl):
            acc.handle_message(m)

    asyncio.run(_read())
    scene_id = acc.session_metadata.scene_id
    vec_map = Artifact(source=usdz_of(scene_id)).map if with_map else None
    inp = acc.build_scenario_eval_input(run_uuid="dagger", run_name="dagger", vec_map=vec_map)
    inp.cameras = None
    driver = {now: resp for now, _q, resp in acc._driver_responses}
    rollout_id = Path(asl).parent.name
    cp = f"{run_dir}/controller/alpasim_controller_{rollout_id}.csv"
    csv = pd.read_csv(cp) if os.path.exists(cp) else None
    return Rollout(asl, run_dir, scene_id, rollout_id, cfg, inp, driver, csv)


_SCORERS = (CollisionScorer, OffRoadScorer, GroundTruthScorer)


def metrics_wide(inp, cfg: EvalConfig) -> pd.DataFrame:
    """Per-tick official metrics (collision, offroad, ground truth) + eval_relevant, one row per timestamp."""
    sim = SimulationResult.from_scenario_input(inp, cfg)
    rets = ScorerGroup([s(cfg) for s in _SCORERS]).calculate(sim)
    cols = {m.name: np.asarray(m.values, dtype=float) for m in rets}
    ts = np.asarray(sim.timestamps_us, dtype=np.int64)
    w = pd.DataFrame(cols)
    w.insert(0, "timestamps_us", ts)
    first = sim.first_driven_timestamp_us
    w["eval_relevant"] = 1.0 if first is None else (ts >= first).astype(float)
    return w


def outcome(w: pd.DataFrame, cfg: EvalConfig) -> dict:
    """Official per-rollout aggregation for one rollout (eval/aggregation main.py + processing.py + scene_score).

    Order as in the code: cut after the first dist_to_gt_trajectory >= max (inclusive), drop rows before the
    first eval_relevant row, cut after the first collision_any|offroad row (inclusive), then max/last.
    """
    w = w.sort_values("timestamps_us").reset_index(drop=True)
    corridor = float(cfg.aggregation_modifiers.max_dist_to_gt_trajectory)
    ev = np.flatnonzero(w.dist_to_gt_trajectory.values >= corridor)
    if len(ev):
        w = w.iloc[: ev[0] + 1]
    rel = np.flatnonzero(w.eval_relevant.values > 0)
    w = w.iloc[rel[0]:] if len(rel) else w.iloc[0:0]
    if len(w) == 0:
        return {"score": float("nan"), "failure_reason": "no_rows"}
    oc = (w.collision_any.values > 0) | (w.offroad.values > 0)
    ev = np.flatnonzero(oc)
    if len(ev):
        w = w.iloc[: ev[0] + 1]
    at_fault = ((w.collision_front.values > 0) | (w.collision_lateral.values > 0)).max()
    row = {
        "progress_clipped_rel": float(w.progress_rel_to_total.values[-1]),
        "gt_dist_traveled_m": float(w.gt_dist_traveled_m.values[-1]),
        "collision_at_fault": float(at_fault),
        "offroad": float(w.offroad.values.max()),
        "left_corridor_laterally": float(w.left_corridor_laterally.values.max()),
    }
    r = score_rollout(row, cfg.scene_score)
    return {
        "score": r.score,
        "failure_reason": r.failure_reason,
        "t_first_us": int(w.timestamps_us.values[0]),
        "t_cut_us": int(w.timestamps_us.values[-1]),
        "max_lat": float(w.lateral_dist_to_gt_trajectory.values.max()),
        **row,
    }


def outcome_from_parquet(path: str, cfg: EvalConfig) -> dict:
    """outcome() on a stored per-rollout metrics.parquet (long format)."""
    m = pd.read_parquet(path)
    w = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="first").reset_index()
    return outcome(w, cfg)


if __name__ == "__main__":
    # Check outcome() against the official chunk-manifest results of the pre-SFT closed-loop runs.
    import sys
    roots = sys.argv[1:] or ["<SFT_ROOT>/closedloop_off", "<SFT_ROOT>/closedloop_off_part2"]
    n = bad = 0
    mism = []
    for root in roots:
        cfg = None
        for cm in sorted(glob.glob(f"{root}/c*/chunk-manifest.json")):
            run_dir = str(Path(cm).parent)
            cfg = cfg or eval_cfg(run_dir)
            for r in json.load(open(cm)).get("results", []):
                if r.get("status") not in ("pass", "fail") or r.get("score") is None:
                    continue
                mp = glob.glob(f"{run_dir}/rollouts/{r['clipgt_id']}/*/metrics.parquet")
                if not mp:
                    continue
                o = outcome_from_parquet(mp[0], cfg)
                n += 1
                same = abs(o["score"] - float(r["score"])) < 1e-9 and (o["failure_reason"] or None) == (r.get("failure_reason") or None)
                if not same:
                    bad += 1
                    mism.append((run_dir, r["clipgt_id"], r["score"], r.get("failure_reason"), o["score"], o["failure_reason"]))
    print(f"checked {n} rollouts, mismatches {bad}")
    for x in mism[:20]:
        print(x)
