#!/usr/bin/env python3
"""DAgger: closed-loop ego simulation with the official AlpaSim controller + vehicle model.

Mirrors the runtime's controller step (alpasim_runtime/events/controller.py, planner_delay_us = 0):
every 0.1 s tick the driver's local-frame trajectory is expressed in the rig frame at the current pose and
sent to System.run_controller_and_vehicle_model (alpasim_controller/system.py), no dynamic-state coercion.
With N=16 the driver returns the same local-frame plan until its next inference (the plan is frozen in the
local frame), which `run()` reproduces with the `replan_every` argument.

Start state: any tick of a logged rollout. The vehicle model state (CG velocities, yaw rate, front steering
angle, longitudinal acceleration) and the last control input are copied from the controller CSV row of
that tick, so the simulated car starts exactly where the logged one was.

Fidelity check (10-08, 9 pre-SFT rollouts, logged driver plans replayed from 3-11 s in): max position error
over the rest of the rollout 1.1-12.8 cm, max yaw error <= 0.28 deg (see sim_check in oracle.py).
"""

from __future__ import annotations

import math
import tempfile

import numpy as np
from omegaconf import OmegaConf

from alpasim_controller.mpc_controller import ControllerConfig, ControllerInput, MPCGains
from alpasim_controller.system import System, create_system
from alpasim_grpc.v0 import common_pb2, controller_pb2
from alpasim_utils.geometry import Pose, Trajectory, pose_from_grpc, pose_to_grpc, trajectory_to_grpc

TICK_US = 100_000


def controller_config(run_dir: str) -> ControllerConfig:
    y = OmegaConf.to_container(OmegaConf.load(f"{run_dir}/controller-config.yaml"))
    return ControllerConfig(mpc_implementation=y.get("mpc_implementation", "nonlinear"), gains=MPCGains(**y.get("gains", {})))


def csv_pose(r) -> Pose:
    return Pose(np.array([r.x, r.y, r.z], dtype=np.float32), np.array([r.qx, r.qy, r.qz, r.qw], dtype=np.float32))


class ControllerSim:
    """One simulated ego, started from a logged controller-CSV row.

    `ground(pose, t_us) -> z | None` stands in for the runtime's physics step (physics_update_mode EGO_ONLY in
    the challenge runs: every tick the ego pose is put on the ground mesh). Without it the planar controller
    keeps the start height, and on a ramp the car ends up metres under the road, where the offroad scorer looks
    for lanes of another level (5361354b: 4.8 m low after 5 s, false offroad). The oracle passes the recorded
    GT height at the same place on the path (the logged ego z, ground-corrected by the runtime, is within
    0.04 m of it on 6 scenes with up to 3.4 m of climb, median -0.10 m on the 22 m ramp of 5361354b; checked
    10-08).
    """

    def __init__(self, row, run_dir: str, ground=None, controller=None):
        """`row`: a controller-CSV row, or row_from_sim() of another sim. `controller`: reuse an MPC controller
        object (its solver setup is the slow part); it is warmed up again for this start state."""
        self.ground = ground
        self._log = tempfile.NamedTemporaryFile(suffix=".csv")
        st = common_pb2.StateAtTime(
            timestamp_us=int(row.timestamp_us), pose=pose_to_grpc(csv_pose(row)),
            state=common_pb2.DynamicState(linear_velocity=common_pb2.Vec3(x=row.vx, y=row.vy, z=0),
                                          angular_velocity=common_pb2.Vec3(x=0, y=0, z=row.wz)))
        if controller is None:
            self.sys = create_system(self._log.name, st, controller_config(run_dir))
        else:
            self.sys = System(log_file=self._log.name, initial_state_grpc=st, controller=controller)
        self.sys._vehicle_model._state[3:8] = [row.vx, row.vy, row.wz, row.front_steering_angle, row.acceleration]
        self.sys.control_input = np.array([row.u_steering_angle, row.u_longitudinal_actuation])
        self._u_log = np.array([row.u_steering_angle, row.u_longitudinal_actuation], dtype=float)
        self._warm = False
        self.t_us = int(row.timestamp_us)
        self.pose = csv_pose(row)
        self.poses = [self.pose]
        self.times = [self.t_us]
        # vehicle state after every tick: x, y, yaw, v_cg_x, v_cg_y, yaw_rate, front_steer, accel
        self.states = [np.array(self.sys._vehicle_model._state, dtype=float).copy()]

    def _warm_up(self, ref_rig: Trajectory, n: int = 5) -> None:
        """Solve the first MPC problem a few times before the first real step.

        The official nonlinear MPC starts IPOPT from an all-zero guess (speed 0) and stops after 30 iterations
        (mpc_impl/nonlinear_mpc.py). In the runtime that only happens once, at the start of a rollout; this sim
        starts mid-rollout every time, and the unconverged first solve braked at -5.7 m/s^2 for 0.2 s at
        139 km/h (aa5f29c2, logged: -0.12). Warm-started repeats of the same problem converge; the previous
        control (the change penalty) is then set back to the logged one.
        """
        st = np.array(self.sys._vehicle_model.state, dtype=float).copy()
        st[:3] = 0.0                                       # System._step resets the origin before the MPC
        inp = ControllerInput(state=st, reference_trajectory=ref_rig, timestamp_us=self.t_us)
        ctrl = self.sys._controller
        for _ in range(n):
            ctrl.compute_control(inp)
        mpc = getattr(ctrl, "_mpc", None)
        if mpc is not None:
            mpc.u0 = self._u_log.reshape(-1, 1)
        self._warm = True

    @property
    def speed(self) -> float:
        return float(self.sys._vehicle_model._state[3])

    @property
    def accel(self) -> float:
        return float(self.sys._vehicle_model._state[7])

    def step(self, plan_local: Trajectory) -> Pose:
        """Advance one 0.1 s tick tracking `plan_local` (rig poses in the local frame).

        Like the driver's FrozenLocalPlan.slice (jm_driver/alpasim_jm/adaptive_temporal.py), only the unexpired
        suffix (poses with timestamp >= now) is sent, unchanged. Sending a plan whose first timestamp lies in the
        past makes the controller re-anchor it at that past pose (System._get_reference_in_rig_frame) and steer
        wildly; that was a bug in the first oracle run (10-08 16:40).
        """
        t_next = self.t_us + TICK_US
        plan_local = suffix(plan_local, self.t_us)
        ref_rig = plan_local.transform(self.pose.inverse())
        if not self._warm:
            self._warm_up(ref_rig)
        req = controller_pb2.RunControllerAndVehicleModelRequest(
            session_uuid="dagger", state=common_pb2.StateAtTime(timestamp_us=self.t_us, pose=pose_to_grpc(self.pose)),
            planned_trajectory_in_rig=trajectory_to_grpc(ref_rig), future_time_us=t_next,
            coerce_dynamic_state=False, pose_reporting_interval_us=TICK_US)
        out = self.sys.run_controller_and_vehicle_model(req)
        self.pose = pose_from_grpc(out.states[-1].pose_local_to_rig)
        if self.ground is not None:
            z = self.ground(self.pose, t_next)
            if z is not None:
                v = np.asarray(self.pose.vec3, dtype=np.float32).copy()
                v[2] = z
                self.pose = Pose(v, np.asarray(self.pose.quat, dtype=np.float32))
        self.t_us = t_next
        self.poses.append(self.pose)
        self.times.append(self.t_us)
        self.states.append(np.array(self.sys._vehicle_model._state, dtype=float).copy())
        return self.pose

    def trajectory(self) -> Trajectory:
        return Trajectory.from_poses(timestamps=np.array(self.times, dtype=np.uint64), poses=self.poses)


def row_from_sim(sim: "ControllerSim"):
    """The current state of a sim in controller-CSV row form (to start another sim from it)."""
    from types import SimpleNamespace
    x = np.asarray(sim.sys._vehicle_model._state, dtype=float)
    u = np.asarray(sim.sys.control_input, dtype=float)
    v, q = np.asarray(sim.pose.vec3, dtype=float), np.asarray(sim.pose.quat, dtype=float)
    return SimpleNamespace(timestamp_us=int(sim.t_us), x=v[0], y=v[1], z=v[2], qx=q[0], qy=q[1], qz=q[2], qw=q[3],
                           vx=x[3], vy=x[4], wz=x[5], front_steering_angle=x[6], acceleration=x[7],
                           u_steering_angle=u[0], u_longitudinal_actuation=u[1])


def track(row, plan: Trajectory, n_ticks: int, run_dir: str, ground=None, controller=None):
    """Drive `plan` (frozen, like an N=16 plan) for n_ticks from the state `row` with the official controller.
    Returns (times, rig poses after each tick, the sim)."""
    s = ControllerSim(row, run_dir, ground=ground, controller=controller)
    for _ in range(n_ticks):
        s.step(plan)
    return s.times[1:], s.poses[1:], s


def suffix(plan: Trajectory, t_us: int) -> Trajectory:
    """Poses with timestamp >= t_us, unchanged (FrozenLocalPlan.slice)."""
    ts = np.asarray(plan.timestamps_us, dtype=np.int64)
    first = int(np.searchsorted(ts, int(t_us), side="left"))
    if first == 0:
        return plan
    if len(ts) - first < 2:
        raise ValueError("frozen plan expired")
    return Trajectory.from_poses(timestamps=ts[first:].astype(np.uint64), poses=[plan.get_pose(i) for i in range(first, len(ts))])


def run(sim: ControllerSim, policy, n_ticks: int, replan_every: int = 16) -> Trajectory:
    """Drive `n_ticks` ticks. `policy(sim, k)` returns a local-frame plan at ticks k % replan_every == 0
    (k counted from the start); in between the last plan is reused, as the N-tick action cache does."""
    plan = None
    for k in range(n_ticks):
        if plan is None or k % replan_every == 0:
            plan = policy(sim, k)
        sim.step(plan)
    return sim.trajectory()


def splice(logged_rig: Trajectory, simulated: Trajectory) -> Trajectory:
    """Logged ego up to the simulation start, simulated afterwards (local frame, rig poses)."""
    t0 = int(simulated.timestamps_us[0])
    ts = np.asarray(logged_rig.timestamps_us)
    keep = [i for i in range(len(ts)) if int(ts[i]) < t0]
    poses = [logged_rig.get_pose(i) for i in keep] + [simulated.get_pose(i) for i in range(len(simulated))]
    times = np.concatenate([ts[keep].astype(np.uint64), np.asarray(simulated.timestamps_us, dtype=np.uint64)])
    return Trajectory.from_poses(timestamps=times, poses=poses)


def yaw_err_deg(a: Pose, b: Pose) -> float:
    return abs(math.degrees((float(a.yaw()) - float(b.yaw()) + math.pi) % (2 * math.pi) - math.pi))
