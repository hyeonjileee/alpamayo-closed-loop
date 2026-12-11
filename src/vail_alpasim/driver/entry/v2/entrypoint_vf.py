"""Value-function driver (D312-D314): the deployed final (G1 225 + hybrid nav + route guard v4, /app/jm_sft/entrypoint.py)
with Q3 replaced by a value function that picks the guidance pair (w for flow steps 0-4 | 5-9) and the time scale k at every fresh plan.
  1. candidates: the value function's pairs (vf_model.npz 'chosen', the default 0.5|0.5 first) sampled from one start noise as one
     packed sequence (entrypoint_gate.py packed mode, D267); every pair is re-timed by each k of the model's grid (time_scale, D303)
  2. every (pair, k) candidate goes through the route guard as the plan would be sent (D314): the guard's check / shift on a copy of
     its session state, restored afterwards, so the real guard call on the sent plan sees the same state as without the preview
  3. inputs (vf_features.py, the same code as vf_train.py): candidate-independent gate entries (speed / accel, perplexity, nav text,
     CoC words, the step-0 velocity fields), ego kinematics, the scene vector (VLM hidden at the prompt end and at the CoC end, hooked
     during prepare_forced_coc), the rear-camera vector (rear_left / rear_right JPEGs kept as bytes when they arrive - the stock service
     drops them - the latest of each decoded and encoded by a frozen ResNet18 on a 2 x 3 grid only at the fresh-plan tick, D313/D314), the session's
     last 3 decisions (history) and the guarded candidate geometry
  4. the MLP ensemble predicts each candidate's cost change vs the default (expected scene-score loss of the plan that would be sent,
     cand_outcomes.py); the pick is the lowest, the default (0.5|0.5, k 1) unless some candidate is predicted lower by > JM_VF_MARGIN
Any error -> the default candidate (vf_error logged). Audit row 0 of every inference: vf_pair, vf_k, vf_pred, vf_ms, rear_ms, guard.
D328 geometric candidates (ctx_geo): a model whose chosen list holds lk / go / ts (geo_cands.py, the same code as the offline labels)
also scores those re-drawn versions of the default (Q3) plan; a geometric pick returns the Q3 block and the plan is re-drawn in
predict() before time_scale and before the route guard of the sent plan, so it is cached and guarded like any plan.
10-25 (ctx_h, vfg2, D349): a model with heads_dim > 0 also takes the time-aware rear / front / side
head outputs (heads_rt.py, temporal_heads3 models in JM_VF_HEADS_DIR/<group>.pt): the camera JPEGs are kept as they arrive, the frames
at the heads' ages are decoded on CPU threads from prepare_forced_coc on (while the CoC is written), encoded and run at the pick; the 32
outputs go after the other inputs, as in training (vf_heads_test3.py). Built FROM hyb_g1s225_gon5e (guard v5e, D345).
Env: JM_VF_MODEL (/app/jm_sft/vf_model.npz), JM_VF_MARGIN (0.01), JM_VF_FORCE_DEFAULT (1 = always the default, the control run),
     JM_GATE_NOISE_SCALE (1.0), JM_VF_REAR_WEIGHTS (/app/jm_sft/resnet18-f37072fd.pth), JM_VF_HEADS_DIR (/app/jm_sft/heads).
"""
from __future__ import annotations
import dataclasses
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/app/jm_sft")
import entrypoint as ep  # noqa: E402
import gate_features as GF  # noqa: E402
import heads_rt as HR  # noqa: E402

# 10-29 VRAM options (SFT D427; vram_opt.py): (3) JM_OPT_TRIM_DINO=1 the heads' DINOv3 trunks keep only the
# stages they run; (4) JM_OPT_BF16_AUX=1 Conv2d / Linear weights of those trunks and of the vision encoder stored in bf16 (both run under
# bf16 autocast); (6) JM_OPT_SHARED_PREFIX=1 one prompt pass + a CoC-suffix pass, the two caches share the prompt; (2) JM_OPT_NO_REAR=1
# no ResNet18 rear grid for the value function while it can never switch (JM_VF_MARGIN >= 99). (1) is PYTORCH_CUDA_ALLOC_CONF in the image.
import vram_opt as VO  # noqa: E402
OPT_TRIM = os.environ.get("JM_OPT_TRIM_DINO", "0") == "1"
OPT_BF16 = os.environ.get("JM_OPT_BF16_AUX", "0") == "1"
OPT_SHARED = os.environ.get("JM_OPT_SHARED_PREFIX", "0") == "1"
if OPT_TRIM or OPT_BF16:
    _heads_init = HR.TemporalHeads.__init__

    def _heads_init_slim(self, *a, **k):
        _heads_init(self, *a, **k)
        print(json.dumps({"event": "vram_opt_heads", "trim": OPT_TRIM, "bf16": OPT_BF16, "trunks": VO.slim_heads(self, OPT_TRIM, OPT_BF16)}), flush=True)
    HR.TemporalHeads.__init__ = _heads_init_slim

# 10-27 vision-module smoke (SFT D387): JM_VM=1 loads the teammates. vision module v1.4 next to the driver, feeds it every camera JPEG,
# starts its JPEG decoding when the CoC starts and calls predict() at every inference. Its outputs are only logged ("event": "vm"); the
# plan is untouched, so the drive must stay identical to the evaluated one and the cost (VRAM, time) is the module's alone.
VM_ON = os.environ.get("JM_VM", "0") == "1"
VM_EVERY = int(os.environ.get("JM_VM_EVERY", "0"))     # 10-27 (SFT D401) > 0: predict() on every N-th Drive call of a session (N = 4 -> every 0.4 s) instead of once per inference
VM_TICK: dict = {}
VM: list = [None]
VM_LOCK = threading.Lock()
if VM_ON:
    sys.path.insert(0, "/app/jm_sft/vm")
    import vm_spec as VMS  # noqa: E402
# 10-27 (SFT D414): JM_VG1=1 - the VG1 vision guard (vg1_driver.py) after the route guard on every Drive
# call: the module output of every JM_VM_EVERY-th call (0.4 s) -> one decision (vg1_driver.decide), held; every call re-times / bends the
# sent plan with it (vg1_driver.apply). Speed = the newest egomotion dynamic state (as the module tables); the route, the car pose and the
# turn-follow state come from the route guard's session. Any error -> the plan as the route guard sent it.
VG1_ON = os.environ.get("JM_VG1", "0") == "1"
if VG1_ON:
    if not (VM_ON and VM_EVERY > 0):
        raise SystemExit("JM_VG1=1 needs JM_VM=1 and JM_VM_EVERY > 0")
    import vg1_driver as VG1  # noqa: E402
    from route_nav.route_guard import _coc_text as RG_COC_TEXT  # noqa: E402
# 10-28 (SFT D422 follow-up): JM_VM_CKPT = the vision module checkpoint (default v1.4; vm_v1.5.pt =
# frozen v1.4 + the x query, every v1.4 output the same, adds out["v15"]). With JM_VG1_RULES containing EDGE_NUDGE / EDGE_VETO the vision
# decision also sets the near road-edge sides (vg1_driver.note_edge) BEFORE the route guard runs on that call; EDGE_VETO wraps the guard
# so that its rule-P shift toward a near side is dropped on that call (logged "vg1_edge_veto").
VM_CKPT = os.environ.get("JM_VM_CKPT", "/app/jm_sft/vm/vm_v1.4.pt")
# 10-28 21:4x (coordinator: "switch both rules to E6"): JM_VM_DEEP = an E6 deep.pt (EDGE_ACCURACY.md) -> vm_edge_rt.DeepVM on top of
# JM_VM_CKPT; only out["v15"] dist_road_left / right come from the branch. Empty = off.
VM_DEEP = os.environ.get("JM_VM_DEEP", "")


def _install_edge_veto(g):
    cur = [None]; o_apply, o_shift = g.apply, g.shift

    def apply_w(session_uuid, response, now_us, nav=None):
        cur[0] = str(session_uuid)
        try:
            return o_apply(session_uuid, response, now_us, nav)
        finally:
            cur[0] = None

    def shift_w(route, now_us, times_us, xy, esc=0.0, headings=None):
        d = o_shift(route, now_us, times_us, xy, esc, headings); sid = cur[0]
        if sid is None or not len(d):
            return d
        blk = VG1.veto_sides(sid)
        if not (blk[0] or blk[1]):
            return d
        s = g._session(sid)
        if s is None:
            return d
        with s.lock:
            car = s.latest_pose
        if car is None:
            return d
        k = int(np.argmax(np.hypot(d[:, 0], d[:, 1]))); lat = -math.sin(car.yaw_rad) * d[k, 0] + math.cos(car.yaw_rad) * d[k, 1]
        if (lat > 0.01 and blk[0]) or (lat < -0.01 and blk[1]):
            print(json.dumps({"event": "vg1_edge_veto", "sid": sid, "t": int(now_us), "lat": round(float(lat), 3), "side": "left" if lat > 0 else "right"}), flush=True)
            return np.zeros_like(d)
        return d

    g.apply = apply_w; g.shift = shift_w


def vm_get():
    with VM_LOCK:
        if VM[0] is None:
            from vm_rt import VisionModule
            t0 = time.perf_counter()
            if VM_DEEP:                  # 10-28: the E6 road-edge branch on top of the v1.5 module (vm_edge_rt.py)
                from vm_edge_rt import DeepVM
                VM[0] = DeepVM(VM_DEEP, "/app/jm_sft/dinov3_repo", "/app/jm_sft/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth",
                               device="cuda", base=VM_CKPT)
            else:
                VM[0] = VisionModule(VM_CKPT, "/app/jm_sft/dinov3_repo",
                                     "/app/jm_sft/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth", device="cuda")
            # 10-30 (EB3 + VRAM (1)-(4)): (4) on the base encoder only, as verified in D430 (with E6, VM[0].enc is the
            # BranchEnc wrapper whose branch holds decoder copies; those stay fp32)
            nb = VO.bf16_conv_linear(getattr(VM[0].enc, "enc", VM[0].enc)) if OPT_BF16 else 0
            print(json.dumps({"event": "vm_loaded", "s": round(time.perf_counter() - t0, 2), "bf16_enc_modules": nb}), flush=True)
        return VM[0]
import vf_features as VFF  # noqa: E402
import vf_krule as VKR  # noqa: E402
import speed_layer as SPL  # noqa: E402

VF_PATH = os.environ.get("JM_VF_MODEL", "/app/jm_sft/vf_model.npz")
MARGIN = float(os.environ.get("JM_VF_MARGIN", "0.01") or 0.01)
OPT_NO_REAR = os.environ.get("JM_OPT_NO_REAR", "0") == "1" and MARGIN >= 99.0     # (2): only while the value function can never switch
FORCE_DEFAULT = os.environ.get("JM_VF_FORCE_DEFAULT", "0") == "1"
NOISE_SCALE = float(os.environ.get("JM_GATE_NOISE_SCALE", "1.0") or 1.0)
REAR_WEIGHTS = os.environ.get("JM_VF_REAR_WEIGHTS", "/app/jm_sft/resnet18-f37072fd.pth")
REAR_CAMS = ("camera_rear_left_70fov", "camera_rear_right_70fov")
HEADS_DIR = os.environ.get("JM_VF_HEADS_DIR", "/app/jm_sft/heads")
# 10-25 00:5x (night-script review): after a switch, the history action entries of the next 3 decisions held the VF's own pick, which no
# training row had (all executed the default; those inputs have sd 1e-6) -> standardized ~1e6, every candidate predicted alike, no switch
# for 3 decisions (vfg1p: 629 inferences, 0 % switched). Now constant training inputs are zeroed (= the training value), and the 3-decision
# pause that vfg1 / vfg1p actually drove with is an explicit rule: JM_VF_COOLDOWN decisions on the default after every switch (default 3).
COOLDOWN = int(os.environ.get("JM_VF_COOLDOWN", "3") or 0)
# 10-25 04:2x (open loop on b1: picks toward a truly occupied side lane 49 -> 8, realized cost -0.00493 -> -0.00488): a candidate moving > 0.3 m
# sideways at 3.2 s (vs the default plan) toward a side whose time-aware side head (heads/side_*.pt, DINOv3 ConvNeXt-T) says occupied with
# probability > JM_VF_SIDE_VETO cannot be picked; 0 = off. Works with heads_dim 0 models (only the side heads run).
SIDE_VETO = float(os.environ.get("JM_VF_SIDE_VETO", "0") or 0)
# 10-25 07:2x (D361, vfg2c): in open loop 98 of vfg2b's 117 go picks came at stops whose CoC named a red light / yield / crossing, nearly all
# first in line (lead within 30 m in <= 8 %) - the outcome labels see no traffic lights and only 3.2 s, so standing looked like lost progress.
# JM_VF_GO_COC_VETO=1 drops the go candidate when the CoC matches GO_VETO_RX and not GO_ALLOW_RX (g2 out-of-fold: go picks 117 -> 22,
# realized -0.0006 +- 0.0003 vs vfg2b); Q3's own plan still decides how far to move up. 0 = off (vfg2b).
GO_COC_VETO = os.environ.get("JM_VF_GO_COC_VETO", "0") == "1"
GO_VETO_RX = re.compile(r"\bred\b|traffic light|signal|yield|\bcross|pedestrian", re.I)
GO_ALLOW_RX = re.compile(r"green|proceed|resume|accelerate|go ahead", re.I)
# 10-25 09:0x: stage 1 before the value function's pick.
# JM_VF_LK_COOLDOWN: after an lk pick, lk candidates cannot win for that many decisions, other candidates stay free (vfg2b_cd0 lost its
# val182 scenes on 7-10 lk picks per drive, D364). JM_VF_COLL_THR > 0 with JM_VF_COLL_MODEL (collision_head.py: candidate GEO points,
# their offset from the default's, step lengths, route features, type / k, ego speed / accel, the 32 head outputs -> MLP 64-32):
# candidates whose P(front / side overlap within 3.2 s) exceeds the threshold cannot win; the default always can. 0 = off.
LK_COOLDOWN = int(os.environ.get("JM_VF_LK_COOLDOWN", "0") or 0)
# 10-25 09:3x: JM_VF_AGREE=1 - a candidate may win only if EVERY ensemble member predicts it better
# than the default (cost change < -margin and GT change <= 0). Open loop g2 (BHxd_R3, per-seed out of fold): agreed switches -0.030 per
# switch, 21 % harmful, 5 new overlaps vs disputed ones -0.018, 29 %, 13; disagreement grows off the training states (vfg2b_cd0's lk).
AGREE = os.environ.get("JM_VF_AGREE", "0") == "1"
# 10-25 12:4x: JM_VF_LOG_Q3=1 logs Q3's own plan as it would have been sent (guard_full: k 1, route guard on a
# copy of the session state; 65 world poses incl. the car's) in every inference's audit row (vf_q3), so decisions where the value
# function executed another candidate still get Q3's candidate labelled (cand_outcomes.py / geo_outcomes.py read it via build_rows.py).
LOG_Q3 = os.environ.get("JM_VF_LOG_Q3", "0") == "1"
# 10-25 13:3x (D369 primary design, pre-registered by <SRV>-75 and passed on the b2 holdout with two seed
# sets): JM_VF_HEAD_SAFETY=1 - no k > 1 while the front head sees a closing lead (time to contact < 4 s, p > 0.5) or a near lead (p > 0.5),
# no k < 1 while the rear head sees a closing follower (time to contact < 6 s, p > 0.5); a group without frames vetoes nothing.
HEAD_SAFETY = os.environ.get("JM_VF_HEAD_SAFETY", "0") == "1"
# 10-25 14:1x (D369 addenda 4-5, <SRV>-75's
# v3c, b2 holdout -1.22 +- 0.49 x 1e-3 per decision vs Q3 with both seed sets): JM_VF_KRULE=v3c - the speed-k rule layer of vf_krule.py around
# the learned pick (rear danger -> no slow-down, 1.05 forced unless front danger / slow-down zone; nav turn within 40 m or a bending Q3 plan
# at >= 10 m/s -> 0.95 forced; approaching lead -> no 1.05; near lead -> k 1; safe -> no 0.95, 1.05 forced on a straight free road below
# 10 m/s; no learned pick while a head group has no frames). Parity with the offline rules on all 13,971 g3 decisions (krule_parity_b2.py).
# 10-25 16:2x (<SRV>-75): JM_VF_KRULE=v3d - v3c + rule 3 (approaching lead) keeps k 1 while the rear head sees a near follower.
KRULE = (os.environ.get("JM_VF_KRULE", "") or "").strip().lower()
if KRULE not in ("", "v3c", "v3d"):
    raise SystemExit(f"JM_VF_KRULE={KRULE}: unknown rule layer (v3c / v3d)")
# 10-25 20:3x (D369 20:3x; <SRV>-75's spec = cf_exact.run(fixmode=True, use=(START, FLOW)) + cf_heads6.head_fn, development
# counterfactual 6 / 35 rear-end endings helped, 0 new collisions): JM_VF_SPEED=fv2 - speed_layer.py on the sent plan. Decided at every fresh
# plan from that decision's heads (incl. heads/front_depart.pt, the departure head v2), applied in predict() before the route guard (as
# apply_geo); a standing plan starts along the guard's route or the last plan that moved. Empty = off.
SPEED = (os.environ.get("JM_VF_SPEED", "") or "").strip().lower()
if SPEED not in ("", "fv2"):
    raise SystemExit(f"JM_VF_SPEED={SPEED}: unknown speed layer (fv2)")
LASTMOVE: dict = {}         # session -> world poses of the last default plan that moved >= 2 m in 3.2 s (a path to start on)
COLL_MODEL = os.environ.get("JM_VF_COLL_MODEL", "/app/jm_sft/coll_model.npz")
COLL_THR = float(os.environ.get("JM_VF_COLL_THR", "0") or 0)
LKCOOL: dict = {}           # session -> decisions left without lk
COOL: dict = {}             # session -> decisions left on the default
# D325 (<SRV>-f5 proposal, D322 follow-up): with a model whose default pair is "q3" (or JM_VF_DEFAULT=q3), packed block 0 runs Q3's own per-step
# weights (policy.select on block 0's state, exactly as q2b04.modeling.sample_with_policy), so the default plan is the deployed
# G1 225 hyb gv4 plan; the value function only switches to another pair (x k) when it predicts that better by > margin
DEFAULT_ENV = (os.environ.get("JM_VF_DEFAULT", "") or "").strip().lower()
# 17:3x: JM_VF_RULE=pareto picks without lambda - only candidates both heads predict no worse than the
# default (cost change < 0 and GT change <= 0) may win, the lowest predicted cost among them; lambda (default) = cost + gt_lambda x GT
RULE = (os.environ.get("JM_VF_RULE", "lambda") or "lambda").strip().lower()
_ERF = np.vectorize(math.erf)
REAR_BUF: dict = {}          # session -> camera -> {frame_end_us: jpeg bytes} (last 8)
HIST: dict = {}              # session -> [(compact state, action vector)] most recent first
SERVICE: list = [None]
GCM: list = [None]          # geo_cands, imported with the runtime (route_nav)
LOCK = threading.Lock()


def _closure(fn, name):
    return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents


def packed_step(model, cache, step_ref):
    """entrypoint_gate.py method A: K candidates as one packed sequence over the shared prefix (no KV copies); update + crop"""
    import torch
    pos1, mask1, prefill = _closure(step_ref, "position_ids"), _closure(step_ref, "attention_mask"), _closure(step_ref, "prefill")
    n = model.action_space.get_action_space_dims()[0]; dtype = next(model.parameters()).dtype
    extra = {"is_causal": False} if model.config.expert_non_causal_attention else {}; dev = pos1.device
    masks = {}

    def mask_for(K):
        if K not in masks:
            m1 = mask1
            fill = False if m1.dtype == torch.bool else torch.finfo(m1.dtype).min
            M = torch.full((m1.shape[0], m1.shape[1], K * n, prefill + K * n), fill, dtype=m1.dtype, device=m1.device)
            for i in range(K):
                M[:, :, i * n:(i + 1) * n, :prefill] = m1[:, :, :, :prefill]
                M[:, :, i * n:(i + 1) * n, prefill + i * n:prefill + (i + 1) * n] = m1[:, :, :, prefill:prefill + n]
            masks[K] = M
        return masks[K]

    def step(x, t):
        K = x.shape[0]
        emb = model.action_in_proj(x.to(dev, dtype), t.view(1, 1, 1).expand(K, 1, 1).to(dev, dtype))
        if emb.dim() == 2:
            emb = emb.view(K, n, -1)
        emb = emb.reshape(1, K * n, emb.shape[-1])
        pos = pos1.repeat(*([1] * (pos1.dim() - 1)), K)
        out = model.expert(inputs_embeds=emb, position_ids=pos, past_key_values=cache, attention_mask=mask_for(K), use_cache=True, **extra)
        cache.crop(prefill)
        h = out.last_hidden_state[:, -K * n:].reshape(K, n, -1)
        return model.action_out_proj(h).view(-1, *model.action_space.get_action_space_dims())
    return step


def time_scale(pred: Any, k: float) -> Any:
    """entrypoint_gate.py (D303): the plan re-timed by k, same length"""
    xy = np.asarray(pred.trajectory_xy, dtype=np.float64); n = len(xy)
    if k == 1.0 or n < 2:
        return pred
    t = np.arange(n + 1, dtype=np.float64); ti = (k * np.arange(1, int(np.floor(n / k)) + 1))[:n]
    xy0 = np.vstack([np.zeros((1, 2)), xy])
    new_xy = np.column_stack([np.interp(ti, t, xy0[:, 0]), np.interp(ti, t, xy0[:, 1])])
    headings = pred.headings
    if headings is not None and len(headings) == n:
        h0 = np.unwrap(np.concatenate([[0.0], np.asarray(headings, dtype=np.float64)]))
        headings = ((np.interp(ti, t, h0) + np.pi) % (2 * np.pi) - np.pi).astype(np.asarray(pred.headings).dtype)
    return dataclasses.replace(pred, trajectory_xy=new_xy.astype(np.asarray(pred.trajectory_xy).dtype), headings=headings)


def retimed_local(xy_rig: np.ndarray, x: float, y: float, yaw: float, now_us: int, k: float):
    """the response the driver sends: [current pose] + the k re-timed plan in the local frame, with its timestamps (cand_outcomes.py)"""
    n = len(xy_rig); t = np.arange(n + 1, dtype=float); xy0 = np.vstack([np.zeros((1, 2)), xy_rig])
    ti = (k * np.arange(1, int(np.floor(n / k)) + 1))[:n] if k != 1.0 else np.arange(1, n + 1, dtype=float)
    p = np.column_stack([np.interp(ti, t, xy0[:, 0]), np.interp(ti, t, xy0[:, 1])]); c, s = math.cos(yaw), math.sin(yaw)
    loc = np.column_stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]])
    return now_us + np.arange(len(loc) + 1, dtype=np.int64) * 100_000, np.vstack([[x, y], loc])


def guard_preview(sid: str, xy_rig: np.ndarray, k: float):
    """guarded candidate points at vf_features.GEO in the t0 rig frame, whether the guard moved it, its max shift (m)"""
    svc = SERVICE[0]; g = getattr(svc, "route_guard", None) if svc is not None else None
    s = g._session(sid) if (g is not None and g.active) else None
    pose = s.latest_pose if s is not None else None
    if pose is None:          # no guard / no pose yet: the plan as is, no route entries
        n = len(xy_rig); t = np.arange(n + 1, dtype=float); xy0 = np.vstack([np.zeros((1, 2)), xy_rig])
        ti = (k * np.arange(1, int(np.floor(n / k)) + 1))[:n] if k != 1.0 else np.arange(1, n + 1, dtype=float)
        p = np.vstack([[0.0, 0.0], np.column_stack([np.interp(ti, t, xy0[:, 0]), np.interp(ti, t, xy0[:, 1])])])
        return p[list(VFF.GEO)], False, 0.0, np.zeros(VFF.NROUTE)
    now = int(pose.timestamp_us); times, xy = retimed_local(xy_rig, pose.x, pose.y, pose.yaw_rad, now, k)
    gxy, fired = xy, False
    with s.lock:
        keep = (s.fire_since_us, s.last_fire_us, list(s.e_hist), s.esc)
        try:
            res = g.check(sid, now, times, xy)
            if res is not None and res["fire"]:
                gxy = xy + g.shift(res["route"], now, times, xy, res.get("esc", 0.0), res.get("headings")); fired = True
        finally:
            s.fire_since_us, s.last_fire_us, s.e_hist, s.esc = keep
    c, sn = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad); d = gxy - gxy[0]
    rig = np.column_stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]])
    with s.lock:
        route = s.route
    rf = VFF.route_features(route, gxy[list(VFF.GEO)], np.array([pose.x, pose.y]))     # D318, as cand_outcomes.py
    return rig[list(VFF.GEO)], fired, float(np.abs(gxy - xy).max()), rf


def guard_full(sid: str, xy_rig: np.ndarray):
    """the default plan as it would be sent (k 1, guard on a copy of the session state): (guard, route, pose, times, 65 local poses)"""
    svc = SERVICE[0]; g = getattr(svc, "route_guard", None) if svc is not None else None
    s = g._session(sid) if (g is not None and g.active) else None
    pose = s.latest_pose if s is not None else None
    if pose is None:
        return None
    now = int(pose.timestamp_us); times, xy = retimed_local(xy_rig, pose.x, pose.y, pose.yaw_rad, now, 1.0)
    gxy = xy
    with s.lock:
        keep = (s.fire_since_us, s.last_fire_us, list(s.e_hist), s.esc)
        try:
            res = g.check(sid, now, times, xy)
            if res is not None and res["fire"]:
                gxy = xy + g.shift(res["route"], now, times, xy, res.get("esc", 0.0), res.get("headings"))
        finally:
            s.fire_since_us, s.last_fire_us, s.e_hist, s.esc = keep
        route = s.route
    return g, route, pose, times, gxy


def _path_headings(rig: np.ndarray, first: float) -> np.ndarray:
    """tangent heading of each pose of a rig-frame path (from [0, 0]); where it moves < 5 cm per 0.1 s the last heading (first: pose 0's)"""
    p = np.vstack([[0.0, 0.0], rig]); d = np.gradient(p, axis=0)[1:]; h = np.arctan2(d[:, 1], d[:, 0]); ok = np.hypot(d[:, 0], d[:, 1]) >= 0.05
    out = np.empty(len(rig)); last = float(first)
    for i in range(len(rig)):
        if ok[i]:
            last = float(h[i])
        out[i] = last
    return out


def apply_geo(pred: Any, geo: tuple) -> Any:
    """D328: the picked geometric candidate drawn on the plan itself (rig frame), before time_scale and the sent plan's route guard"""
    typ, sid, v_car = geo
    try:
        g = SERVICE[0].route_guard; s = g._session(sid)
        with s.lock:
            route, pose = s.route, s.latest_pose
        xy_rig = np.asarray(pred.trajectory_xy, dtype=np.float64)
        now = int(pose.timestamp_us); times, loc = retimed_local(xy_rig, pose.x, pose.y, pose.yaw_rad, now, 1.0)
        new = GCM[0].make(typ, g, route, pose, now, times, loc, v_car)
        if new is None:
            raise RuntimeError(f"{typ} not available at execution")
        c, sn = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad); d = new[1:] - np.array([pose.x, pose.y])
        rig = np.column_stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]])
        headings = pred.headings
        if headings is not None and len(headings) == len(rig):
            headings = _path_headings(rig, float(np.asarray(headings)[0])).astype(np.asarray(pred.headings).dtype)
        return dataclasses.replace(pred, trajectory_xy=rig.astype(np.asarray(pred.trajectory_xy).dtype), headings=headings)
    except Exception as e:  # never break a drive: the default (Q3) plan as is
        print(json.dumps({"event": "vf_error", "where": "apply_geo", "error": repr(e)[:400]}), flush=True)
        return pred


def head_files() -> dict:
    """group -> head checkpoint: the value function's groups, plus front_depart when the speed layer is on"""
    gs = HR.GROUPS + (("front_depart",) if SPEED else ())
    return {g: f"{HEADS_DIR}/{g}.pt" for g in gs if os.path.exists(f"{HEADS_DIR}/{g}.pt")}


def _start_path(sid: str, pose: Any, route: Any, g: Any):
    """a path to start a standing plan on: the guard's route from the car (its offset fading over 5 m) when it covers the car, else the rest of
    the last default plan that moved (from the point nearest the car), else None"""
    car = np.array([pose.x, pose.y])
    try:
        if route is not None:
            sc, e, _ = g._project(route, car, pose.yaw_rad)
            if route.covers(sc):
                ss = np.minimum(sc + np.arange(0.5, 80.5, 0.5), route.length); i = np.clip(np.searchsorted(route.cum, ss) - 1, 0, len(route.d) - 1)
                nrm = np.column_stack([-route.d[i, 1], route.d[i, 0]]) / np.maximum(route.seg_len[i], 1e-9)[:, None]
                pts = np.column_stack([np.interp(ss, route.cum, route.p[:, 0]), np.interp(ss, route.cum, route.p[:, 1])])
                return pts + (e * np.maximum(0.0, 1.0 - (ss - sc) / 5.0))[:, None] * nrm
    except Exception:
        pass
    lm = LASTMOVE.get(sid)
    if lm is None:
        return None
    j = int(np.argmin(np.hypot(*(lm - car).T))); rest = lm[j + 1:]
    return rest if len(rest) >= 2 and float(np.sum(np.hypot(*np.diff(np.vstack([car, rest]), axis=0).T))) >= 2.0 else None


def _vg1_start_path(sid: str, pose: Any, route: Any, g: Any):
    """D417: fv2c's start path (route, else the last plan that moved), else 10 m straight ahead along the car's heading"""
    p = _start_path(sid, pose, route, g)
    if p is None:
        p = np.array([pose.x, pose.y]) + np.outer(np.arange(0.5, 10.5, 0.5), [math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)])
    return p


def apply_speed(pred: Any, sp: tuple) -> Any:
    """10-25 20:4x: the speed layer's decision (speed_layer.decide) applied to the plan itself (rig frame), before the sent plan's route guard"""
    d, sid = sp
    try:
        g = SERVICE[0].route_guard; s = g._session(sid)
        with s.lock:
            route, pose = s.route, s.latest_pose
        xy_rig = np.asarray(pred.trajectory_xy, dtype=np.float64)
        now = int(pose.timestamp_us); _, loc = retimed_local(xy_rig, pose.x, pose.y, pose.yaw_rad, now, 1.0)
        new, info = SPL.retime_plan(loc, d, _start_path(sid, pose, route, g) if d["mode"] == "START" else None)
        print(json.dumps({"event": "vf_speed_applied", "session": sid, "mode": d["mode"], "target": d["target"], **info}), flush=True)
        if new is None:
            return pred
        c, sn = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad); dd = new[1:] - np.array([pose.x, pose.y])
        rig = np.column_stack([c * dd[:, 0] + sn * dd[:, 1], -sn * dd[:, 0] + c * dd[:, 1]])
        headings = pred.headings
        if headings is not None and len(headings) == len(rig):
            headings = _path_headings(rig, float(np.asarray(headings)[0])).astype(np.asarray(pred.headings).dtype)
        return dataclasses.replace(pred, trajectory_xy=rig.astype(np.asarray(pred.trajectory_xy).dtype), headings=headings)
    except Exception as e:  # never break a drive: the plan as is
        print(json.dumps({"event": "vf_error", "where": "apply_speed", "error": repr(e)[:400]}), flush=True)
        return pred


class ValueFunction:
    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False); self.z = z
        self.pairs = [str(p) for p in z["pairs"]]; self.chosen = [str(p) for p in z["chosen"]]; self.kgrid = [float(k) for k in z["kgrid"]]
        self.n_models = int(z["n_models"]); self.default = str(z["default_pair"])
        self.n_out = int(z["n_out"]) if "n_out" in z.files else 1; self.gt_lambda = float(z["gt_lambda"]) if "gt_lambda" in z.files else 0.0
        self.P = {k: z[k].astype(np.float64) for k in ("scene_p_mu", "scene_p", "scene_c_mu", "scene_c", "rear_mu", "rear")}
        self.rear_used = bool(np.any(self.P["rear"] != 0))       # False for heads-instead-of-rear models (vf_heads_test3.py --drop rear)
        self.nfeat = int(len(z["m0_mu"]))   # models trained before the route entries (D318) take NROUTE fewer inputs (they are last)
        self.heads_dim = int(z["heads_dim"]) if "heads_dim" in z.files else 0      # 10-25: time-aware head outputs, after all other inputs
        self.heads_frames = {str(g): int(n) for g, n in zip(z["heads_frames_groups"], z["heads_frames_n"])} if "heads_frames_groups" in z.files else {}
        self.heads_cov = {str(g): float(c) for g, c in zip(z["heads_groups"], z["heads_cov"])} if "heads_cov" in z.files else {}

    def predict(self, X: np.ndarray) -> np.ndarray:
        h = self.heads(X)
        return h[:, 0] + (self.gt_lambda * h[:, 1] if h.shape[1] > 1 else 0.0)

    def heads(self, X: np.ndarray) -> np.ndarray:
        """(n, n_out) mean over the ensemble of each head on its own scale"""
        return self.heads_all(X).mean(0)

    def heads_all(self, X: np.ndarray) -> np.ndarray:
        """(n_models, n, n_out): each ensemble member's heads on their own scale (JM_VF_AGREE needs them one by one)"""
        X = np.asarray(X, np.float64); out = []
        for i in range(self.n_models):
            sd = self.z[f"m{i}_sd"]; h = (X - self.z[f"m{i}_mu"]) / sd
            h[:, sd <= 1e-5] = 0.0             # inputs that never varied in training: their training value (10-25 fix, see COOLDOWN)
            for j in range(3):
                h = h @ self.z[f"m{i}_W{j}"].T.astype(np.float64) + self.z[f"m{i}_b{j}"]
                if j < 2:
                    h = 0.5 * h * (1 + _ERF(h / math.sqrt(2)))
            if f"m{i}_scale" in self.z.files:
                h = h * self.z[f"m{i}_scale"]
            out.append(h if h.ndim == 2 else h[:, None])
        return np.stack(out)


class CollisionHead:
    """collision_head.py's MLP 64-32 (exact GELU as torch), inputs in its feats() layout; P(front / side overlap within 3.2 s)"""
    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False); self.z = {k: z[k].astype(np.float64) for k in ("mu", "sd", "W0", "b0", "W1", "b1", "W2", "b2")}
        self.n_feat = int(z["n_feat"])

    @staticmethod
    def features(cols, G, gd, gate, Hv):
        gd = np.asarray(gd, np.float64); F = []
        for (j, kv) in cols:
            g = np.asarray(G[(j, kv)][0], np.float64); rf = np.asarray(G[(j, kv)][3], np.float64)
            steps = np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], g]), axis=0), axis=1)
            dflt = (not isinstance(j, str)) and j == 0
            typ = [float(dflt), float(j == "lk"), float(j == "go"), float(j == "ts"), float((not isinstance(j, str)) and j != 0), float(kv)]
            F.append(np.concatenate([g.ravel(), (g - gd).ravel(), steps, rf, typ, [float(gate[0]), float(gate[1])], np.asarray(Hv, np.float64)]))
        return np.array(F)

    def prob(self, F: np.ndarray) -> np.ndarray:
        z = self.z; sd = z["sd"]; h = (np.asarray(F, np.float64) - z["mu"]) / sd; h[:, sd <= 1e-5] = 0.0
        h = h @ z["W0"].T + z["b0"]; h = 0.5 * h * (1 + _ERF(h / math.sqrt(2)))
        h = h @ z["W1"].T + z["b1"]; h = 0.5 * h * (1 + _ERF(h / math.sqrt(2)))
        return 1.0 / (1.0 + np.exp(-(h @ z["W2"].T + z["b2"])[:, 0]))


class RearEncoder:
    """frozen ResNet18 trunk (ImageNet weights) on the GPU; frames decoded on the CPU exactly as rear_embed.py"""
    def __init__(self, device):
        import torch, torchvision
        m = torchvision.models.resnet18(); m.load_state_dict(torch.load(REAR_WEIGHTS, map_location="cpu"))
        self.net = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4).eval().to(device)   # fp32 (smoke 10-24: half under the driver's autocast failed)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, sid: str):
        """-> (2 cameras, 1 frame, 6 x 512) grid features of the latest rear frames (vf_features.rear_raw), and whether both were there"""
        import torch
        from torchvision.io import decode_jpeg
        with LOCK:
            buf = {c: dict(v) for c, v in REAR_BUF.get(sid, {}).items()}
        imgs = []
        for cam in REAR_CAMS:
            ts = sorted(buf.get(cam, {}), reverse=True)
            if not ts:
                return np.zeros((2, 1, 6 * 512), np.float32), False
            x = decode_jpeg(torch.frombuffer(bytearray(buf[cam][ts[0]]), dtype=torch.uint8))
            imgs.append(torch.nn.functional.interpolate(x[None].float() / 255.0, size=(224, 384), mode="bilinear", antialias=True, align_corners=False)[0])
        x = ((torch.stack(imgs) - self.mean) / self.std).to(self.device)
        with torch.autocast(device_type=x.device.type, enabled=False), torch.inference_mode():     # fp32 as rear_embed.py (CPU fp32)
            f = torch.nn.functional.adaptive_avg_pool2d(self.net(x.float()), (2, 3)).flatten(1).cpu().numpy()
        return f.reshape(2, 1, -1), True


def last_decoder_layer(model):
    """the VLM's text decoder layers (the longest ModuleList named 'layers' under model.vlm), last element (as qsel_label.py)"""
    import torch
    best = None
    for name, m in model.vlm.named_modules():
        if name.endswith("layers") and isinstance(m, torch.nn.ModuleList) and "visual" not in name:
            if best is None or len(m) > len(best[1]):
                best = (name, m)
    return best[1][-1]


def main() -> None:
    base = ep._load_base_adapter()
    original_load_runtime = base.load_runtime
    original_cls = ep._sft_model_class
    holder: dict = {}
    vf = ValueFunction(VF_PATH)
    geo_types = [t for t in vf.chosen if t in ("lk", "go", "ts")]           # D328: drawn from the default plan, not sampled
    pairs = [vf.default] + [p for p in vf.chosen if p != vf.default and p not in geo_types]     # block 0 = the default (Q3's schedule in q3 mode)
    q3_mode = vf.default == "q3" or DEFAULT_ENV == "q3"
    pair_t = [(0.5, 0.5) if p == "q3" else tuple(float(v) for v in p.split("|")) for p in pairs]   # q3: row 0 is replaced step by step
    npairs = len(vf.pairs)

    def vf_class(base_cls):
        sft_cls = original_cls(base_cls)

        class SftB858Model(sft_cls):
            def predict(self, prediction_input: Any) -> Any:
                pred = super().predict(prediction_input)
                k = float(holder.pop("k", 1.0)); geo = holder.pop("geo", None); sp = holder.pop("speed", None)
                if geo is not None:
                    pred = apply_geo(pred, geo)
                if sp is not None:
                    pred = apply_speed(pred, sp)
                return time_scale(pred, k) if k != 1.0 else pred
        return SftB858Model

    def load_runtime(bundle_root: Path, loop: Any) -> Any:
        base._load_golden_driver(bundle_root)
        import torch
        import alpamayo15_runtime.adaptive_model as adaptive_model
        import alpamayo15_runtime.adaptive_service as adaptive_service
        from jm_b858q3_runtime import B858Q3RouteAdaptiveModel
        from q2b04 import modeling
        from route_nav.adapters import navigating_service_class
        from route_nav.prompt_context import current_navigation_text
        if geo_types:
            import geo_cands
            GCM[0] = geo_cands

        original_prepare = VO.prepare_forced_coc_shared if OPT_SHARED else modeling.prepare_forced_coc
        print(json.dumps({"event": "vram_opt", "shared_prefix": OPT_SHARED, "trim_dino": OPT_TRIM, "bf16_aux": OPT_BF16, "no_rear": OPT_NO_REAR,
                          "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")}), flush=True)
        original_sample = modeling.sample_with_policy
        rear_enc: list = [None]; layer: list = [None]; heads: list = [None]; coll: list = [None]
        use_heads = bool(vf.heads_dim) or SIDE_VETO > 0 or COLL_THR > 0 or HEAD_SAFETY or bool(KRULE) or bool(SPEED)     # 10-25 13:2x: the collision head / head safety need the head outputs too

        def prepare(model, model_input, coc_text, device, max_tokens=128):
            holder["coc"] = coc_text
            if vf.heads_dim and not FORCE_DEFAULT:      # 10-25: decode the heads' frames on CPU threads while the CoC is written (veto-only: lazily, when needed)
                try:
                    if heads[0] is None:
                        heads[0] = HR.TemporalHeads(head_files(), REAR_WEIGHTS, device)
                    act = adaptive_model._ACTIVE_SESSION.get()
                    if act is not None:
                        heads[0].start(str(act[0]))
                except Exception as e:
                    print(json.dumps({"event": "vf_error", "where": "heads_start", "error": repr(e)[:400]}), flush=True)
            if VM_ON:
                try:
                    act = adaptive_model._ACTIVE_SESSION.get()
                    if act is not None:
                        vm_get().start(str(act[0]))
                except Exception as e:
                    print(json.dumps({"event": "vm_error", "where": "start", "error": repr(e)[:300]}), flush=True)
            holder["hist"] = model_input["ego_history_xyz"].detach().float().cpu().numpy().reshape(-1, 3)
            holder["n_prompt"] = int(model_input["tokenized_data"]["input_ids"].shape[1])
            if layer[0] is None:
                layer[0] = last_decoder_layer(model)
            grab = []
            hook = layer[0].register_forward_hook(lambda m, i, o: grab.append(((o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy(),
                                                                               int((o[0] if isinstance(o, tuple) else o).shape[1]))))
            try:
                return original_prepare(model, model_input, coc_text, device, max_tokens=max_tokens)
            finally:
                hook.remove(); holder["grab"] = grab

        def sample_vf(context, command, scene_feature, policy=None, seed=42, steps=10, fixed_weight=1.0):
            t_start = time.perf_counter(); holder["k"] = 1.0; holder.pop("geo", None); v_car = 0.0; geo_avail = []; h_missing, heads_ms = None, 0.0; veto_info = None; go_vetoed = False; Hv = None; coll_info = None; q3_log = None; head_info = None; krule_info = None; speed_info = None
            active = adaptive_model._ACTIVE_SESSION.get(); sid = None if active is None else str(active[0])
            if VM_ON and VM_EVERY == 0 and sid is not None:          # synchronous, in the inference path: its time counts in the inference time
                try:
                    t_vm = time.perf_counter(); hp = np.asarray(holder.get("hist", np.zeros((0, 3))), np.float64)[:, :2]
                    v_vm = float(np.hypot(*(hp[-1] - hp[-3]))) / 0.2 if len(hp) >= 3 else None
                    o_vm = vm_get().predict(sid, v_vm)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    rec = {"event": "vm", "sid": sid, "ms": round(1000.0 * (time.perf_counter() - t_vm), 1), "ok": o_vm is not None,
                           "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20) if torch.cuda.is_available() else None}
                    if o_vm is not None:
                        f0, ll = o_vm["lanes"]["F0"], o_vm.get("lane_lines", {})
                        rec.update(detail=o_vm["ms_detail"], v=v_vm, F0_p=round(f0["present"], 3), F0_gap=round(f0["gap"], 2), R0_ttc=round(o_vm["lanes"]["R0"]["ttc"], 2) if math.isfinite(o_vm["lanes"]["R0"]["ttc"]) else None,
                                   ln_offset=round(ll.get("offset", float("nan")), 3))
                    print(json.dumps(rec), flush=True)
                except Exception as e:
                    print(json.dumps({"event": "vm_error", "where": "predict", "error": repr(e)[:300]}), flush=True)
            model = context.model; xb = None
            try:
                fc = packed_step(model, context.cache_coc, context.step_coc)
                fp = packed_step(model, context.cache_prompt, context.step_prompt)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                x0 = NOISE_SCALE * torch.randn(1, *model.diffusion.x_dims, device=context.device)
                tt = torch.linspace(0.0, 1.0, steps + 1, device=context.device)
                Wu = torch.tensor([[p[0]] * 5 + [p[1]] * 5 for p in pair_t]).to(context.device)
                xb = x0.expand(len(pair_t), *x0.shape[1:]).clone()
                q3 = q3_mode and policy is not None; q3log, prev = [], float(fixed_weight)
                for k in range(steps):
                    vc, vp = fc(xb, tt[k]), fp(xb, tt[k])
                    if k == 0:
                        vc0, vp0 = vc[:1], vp[:1]
                    wk = Wu[:, k].to(vp.dtype).clone()
                    if q3:                 # block 0: Q3's weight for this step from block 0's own state (q2b04.modeling.sample_with_policy)
                        st = modeling.make_state(command, k, steps, float(tt[k]), float(tt[k + 1] - tt[k]), 1.0, prev, xb[0:1], vc[0:1], vp[0:1])
                        w0, det = policy.select(scene_feature, st); wk[0] = float(w0); prev = float(w0)
                        q3log.append({"step": k, "weight": float(w0), **det})
                    xb = (xb + (tt[k + 1] - tt[k]).to(vp.dtype) * (vp + wk.view(-1, 1, 1) * (vc - vp))).detach()
                n = xb.shape[0]
                xyz = model.action_space.action_to_traj(xb, context.history_xyz.expand(n, *context.history_xyz.shape[1:]).contiguous(),
                                                        context.history_rot.expand(n, *context.history_rot.shape[1:]).contiguous())[0]
                xyz = xyz.detach().float().cpu().numpy().reshape(n, -1, 3)
                t_cand = time.perf_counter()
                if FORCE_DEFAULT:
                    jp, kk, rp, rear_ok, rear_ms, fires = 0, 1.0, None, None, 0.0, None
                else:
                    nav = current_navigation_text(); coc = holder.get("coc", "")
                    gate = VFF.gate_state(GF, holder["hist"], nav, coc, float(scene_feature), vc0[0].float().cpu().numpy(), vp0[0].float().cpu().numpy())
                    grab = holder.get("grab") or []; lens = [g[1] for g in grab]
                    h_coc = grab[int(np.argmax(lens))][0] if grab else np.zeros(4096)
                    h_prompt = grab[int(np.argmin([abs(L - holder.get("n_prompt", 0)) for L in lens]))][0] if grab else np.zeros(4096)
                    if OPT_SHARED and len(grab) == 2:     # (6): calls = [prompt pass, CoC-suffix pass]; right after CoC = the suffix pass's last position
                        h_prompt, h_coc = grab[0][0], grab[1][0]
                    t_r = time.perf_counter()
                    if not vf.rear_used or OPT_NO_REAR:            # 10-25 09:3x: a model with the rear grid replaced by the heads (--drop rear) projects it to 0
                        rear, rear_ok = np.zeros((2, 1, 6 * 512), np.float32), None      # (the encoder cost 69 ms per decision for nothing)
                    else:
                        if rear_enc[0] is None:
                            rear_enc[0] = RearEncoder(context.device)
                        rear, rear_ok = rear_enc[0](sid)
                    rear_ms = 1000.0 * (time.perf_counter() - t_r)
                    S, compact = VFF.state_vector(gate, holder["hist"], h_prompt, h_coc, rear, vf.P)
                    prev = HIST.get(sid, [])
                    n_act = npairs + 1; Hh = VFF.history_vector(prev, len(compact), n_act)
                    cols, X, fires = [], [], []
                    G = {}
                    for j, p in enumerate(pairs):
                        for kv in vf.kgrid:
                            G[(j, kv)] = guard_preview(sid, xyz[j][:, :2].astype(np.float64), kv)
                    gd = G[(0, 1.0)][0]
                    gb = guard_full(sid, xyz[0][:, :2].astype(np.float64)) if (geo_types or LOG_Q3) else None
                    if LOG_Q3 and gb is not None:     # DAgger rows: Q3's plan as it would have been sent, also when another candidate is executed
                        q3_log = {"t0": int(gb[2].timestamp_us), "xy": np.round(np.asarray(gb[4], np.float64), 3).ravel().tolist()}
                    if gb is not None and geo_types:  # D328: lk / go / ts from the default plan as it would be sent, x k (as geo_outcomes.py)
                        g_, route_, pose_, times_, gxy_ = gb; v_car = GCM[0].car_speed(holder["hist"]); cg, sg = math.cos(pose_.yaw_rad), math.sin(pose_.yaw_rad)
                        for t_ in geo_types:
                            if t_ == "go" and GO_COC_VETO and GO_VETO_RX.search(coc or "") and not GO_ALLOW_RX.search(coc or ""):
                                go_vetoed = True
                                continue
                            xy_t = GCM[0].make(t_, g_, route_, pose_, int(pose_.timestamp_us), times_, gxy_, v_car)
                            if xy_t is None:
                                continue
                            geo_avail.append(t_)
                            for kv in vf.kgrid:
                                xr = GCM[0].retime(xy_t, kv); dd = xr - xr[0]
                                rig = np.column_stack([cg * dd[:, 0] + sg * dd[:, 1], -sg * dd[:, 0] + cg * dd[:, 1]])
                                G[(t_, kv)] = (rig[list(VFF.GEO)], False, 0.0, VFF.route_features(route_, xr[list(VFF.GEO)], np.array([pose_.x, pose_.y])))
                    dgy = []
                    for (j, kv), (g, fired, sh, rf) in G.items():
                        cv = VFF.cand_vector(g, gd, float(S[0]), vf.pairs.index(j if isinstance(j, str) else pairs[j]), kv, npairs, rf)
                        cols.append((j, kv)); X.append(np.concatenate([S, Hh, cv])); fires.append(int(fired))
                        dgy.append(float(np.asarray(g)[list(VFF.GEO).index(32), 1] - np.asarray(gd)[list(VFF.GEO).index(32), 1]))
                    dgy = np.array(dgy); veto_info = None
                    X = np.stack(X); nbase = vf.nfeat - vf.heads_dim
                    if X.shape[1] == nbase + VFF.NROUTE:
                        X = X[:, :nbase]
                    if vf.heads_dim:          # 10-25: the 32 head outputs (7 + missing flag per group) after all other inputs, as in training
                        if heads[0] is None:
                            heads[0] = HR.TemporalHeads(head_files(), REAR_WEIGHTS, context.device)
                        for g_, n_ in vf.heads_frames.items():     # the loaded heads must be the ones the value function was trained with
                            if heads[0].info.get(g_, (0, None))[0] != n_:
                                raise RuntimeError(f"head {g_}: {heads[0].info.get(g_)} frames loaded, model trained with {n_}")
                        Hv, h_missing, heads_ms = heads[0].outputs(sid)
                        for gi_, g_ in enumerate(HR.GROUPS):      # a group the value function never saw present: as in training (zeros + flag)
                            if vf.heads_cov.get(g_, 1.0) <= 0.0:
                                Hv[gi_ * (HR.NH + 1):(gi_ + 1) * (HR.NH + 1)] = 0.0; Hv[gi_ * (HR.NH + 1) + HR.NH] = 1.0
                        X = np.concatenate([X, np.repeat(Hv[None].astype(X.dtype), len(X), 0)], 1)
                    hall = vf.heads_all(X); hh = hall.mean(0); i0 = cols.index((0, 1.0))
                    rp = hh[:, 0] + (vf.gt_lambda * hh[:, 1] if hh.shape[1] > 1 else 0.0); p = rp - rp[i0]; p[i0] = 0.0
                    if RULE == "pareto" and hh.shape[1] > 1:
                        pc, pg = hh[:, 0] - hh[i0, 0], hh[:, 1] - hh[i0, 1]
                        p = np.where((pc < 0) & (pg <= 0), pc, np.inf); p[i0] = 0.0
                    if AGREE and hall.shape[2] > 1:                     # every member must agree the candidate is better
                        agree = np.all((hall[:, :, 0] - hall[:, [i0], 0] < -MARGIN) & (hall[:, :, 1] - hall[:, [i0], 1] <= 0), axis=0)
                        p = np.where(agree, p, np.inf); p[i0] = 0.0
                    if HEAD_SAFETY and bool(np.any(p < -MARGIN)):          # stage 1: head safety filter on the speed of the candidate
                        if Hv is None:
                            if heads[0] is None:
                                heads[0] = HR.TemporalHeads(head_files(), REAR_WEIGHTS, context.device)
                            Hv, h_missing, heads_ms = heads[0].outputs(sid)
                        fo, ro = HR.GROUPS.index("front") * (HR.NH + 1), HR.GROUPS.index("rear") * (HR.NH + 1)
                        sg_ = lambda v: 1.0 / (1.0 + math.exp(-float(v)))
                        f_ok, r_ok = Hv[fo + HR.NH] == 0, Hv[ro + HR.NH] == 0
                        no_fast = bool(f_ok and (sg_(Hv[fo + 1]) > 0.5 or sg_(Hv[fo + 0]) > 0.5)); no_slow = bool(r_ok and sg_(Hv[ro + 1]) > 0.5)
                        kv_ = np.array([float(k_) for _, k_ in cols])
                        hveto = (no_fast & (kv_ > 1.0)) | (no_slow & (kv_ < 1.0)); hveto[i0] = False
                        p = np.where(hveto, np.inf, p); head_info = {"no_fast": no_fast, "no_slow": no_slow, "vetoed": int(hveto.sum())}
                    if LK_COOLDOWN > 0 and LKCOOL.get(sid, 0) > 0:      # stage 1: no lk right after lk picks
                        p = np.where(np.array([j_ == "lk" for j_, _ in cols]), np.inf, p); p[i0] = 0.0
                    if COLL_THR > 0 and bool(np.any(p < -MARGIN)):       # stage 1: collision head, only when some candidate could win
                        if coll[0] is None:
                            coll[0] = CollisionHead(COLL_MODEL)
                        if Hv is None:
                            if heads[0] is None:
                                heads[0] = HR.TemporalHeads(head_files(), REAR_WEIGHTS, context.device)
                            Hv, h_missing, heads_ms = heads[0].outputs(sid)
                        pcoll = coll[0].prob(CollisionHead.features(cols, G, gd, gate, Hv)); cveto = pcoll > COLL_THR; cveto[i0] = False
                        p = np.where(cveto, np.inf, p); coll_info = {"vetoed": int(cveto.sum()), "max_p": round(float(pcoll.max()), 3)}
                    # 10-25 04:3x (smoke +9.5 % with the heads on every inference): the side heads run only when a candidate that could win
                    # (predicted better than the default by more than the margin) moves > 0.3 m sideways; otherwise nothing can be vetoed
                    if SIDE_VETO > 0 and not (COOL.get(sid, 0) > 0) and bool(np.any((p < -MARGIN) & (np.abs(dgy) > 0.3))):
                        if heads[0] is None:
                            heads[0] = HR.TemporalHeads(head_files(), REAR_WEIGHTS, context.device)
                        if Hv is None:
                            Hv, h_missing, heads_ms = heads[0].outputs(sid)
                        pr_ = {}
                        for g_ in ("side_left", "side_right"):
                            o_ = HR.GROUPS.index(g_) * (HR.NH + 1)
                            pr_[g_] = 0.0 if (h_missing or {}).get(g_, True) else float(1 / (1 + math.exp(-float(Hv[o_]))))
                        veto = ((pr_["side_left"] > SIDE_VETO) & (dgy > 0.3)) | ((pr_["side_right"] > SIDE_VETO) & (dgy < -0.3)); veto[i0] = False
                        p = np.where(veto, np.inf, p); veto_info = {"p_left": round(pr_["side_left"], 3), "p_right": round(pr_["side_right"], 3), "vetoed": int(veto.sum())}
                    if KRULE in ("v3c", "v3d"):        # speed-k rule layer (vf_krule.py): blocked k for the learned pick, forced k after it
                        if Hv is None:
                            if heads[0] is None:
                                heads[0] = HR.TemporalHeads(head_files(), REAR_WEIGHTS, context.device)
                            Hv, h_missing, heads_ms = heads[0].outputs(sid)
                        krule_info = (VKR.v3d if KRULE == "v3d" else VKR.v3c)(Hv, HR.GROUPS, float(gate[0]), nav, gd, VFF.GEO)
                        kbl = np.array([j_ != 0 or (not krule_info["learn"]) or any(abs(float(k_) - b_) < 1e-6 for b_ in krule_info["blocked"]) for j_, k_ in cols])
                        p = np.where(kbl, np.inf, p); p[i0] = 0.0
                    i = int(np.argmin(p)); cool = COOL.get(sid, 0)
                    if p[i] > -MARGIN or cool > 0:
                        i = i0
                    if krule_info is not None and krule_info["forced"] is not None:     # as the offline rules: the forced k replaces the learned pick
                        i = next(c_ for c_, (j_, k_) in enumerate(cols) if j_ == 0 and abs(float(k_) - krule_info["forced"]) < 1e-6)
                    COOL[sid] = max(cool - 1, 0) if cool > 0 else (COOLDOWN if i != i0 else 0)
                    jp, kk = cols[i]
                    LKCOOL[sid] = LK_COOLDOWN if jp == "lk" else max(LKCOOL.get(sid, 0) - 1, 0)
                    with LOCK:
                        HIST[sid] = [(compact, VFF.action_vector(vf.pairs.index(jp if isinstance(jp, str) else pairs[jp]), kk, npairs))] + prev[:VFF.NHIST - 1]
                    if SPEED == "fv2":                 # speed layer (speed_layer.py): decide here from this decision's heads, apply in predict()
                        if Hv is None:
                            if heads[0] is None:
                                heads[0] = HR.TemporalHeads(head_files(), REAR_WEIGHTS, context.device)
                            Hv, h_missing, heads_ms = heads[0].outputs(sid)
                        dep = (heads[0].extra.get(sid) or {}).get("front_depart") if heads[0] is not None else None
                        hp = np.asarray(holder["hist"], np.float64)[:, :2]
                        v_1s = float(np.hypot(*(hp[-11] - hp[-13]))) / 0.2 if len(hp) >= 13 else float(gate[0])
                        speed_info = SPL.decide(Hv, HR.GROUPS, dep, float(gate[0]), v_1s, holder.get("coc", ""))
                        gm = guard_full(sid, xyz[0][:, :2].astype(np.float64))
                        if gm is not None and float(np.hypot(*(gm[4][32] - gm[4][0]))) >= 2.0:
                            LASTMOVE[sid] = np.asarray(gm[4], np.float64)
                        if speed_info["mode"] is not None and jp == 0 and kk == 1.0:
                            holder["speed"] = (speed_info, sid)
                vf_pair = jp if isinstance(jp, str) else pairs[jp]
                if isinstance(jp, str):          # geometric pick: the default block, re-drawn in predict()
                    holder["geo"] = (jp, sid, v_car); jp = 0
                holder["k"] = kk
                pair = pair_t[jp]; wj = [pair[0]] * 5 + [pair[1]] * 5
                log = [dict(r) for r in q3log] if (q3 and jp == 0) else [{"step": k, "weight": float(wj[k])} for k in range(steps)]
                log[0].update({"vf_pair": vf_pair, "vf_k": kk, "vf_geo_avail": geo_avail, "vf_v_car": round(v_car, 3), "vf_q3_mode": q3, "vf_ms": round(1000.0 * (time.perf_counter() - t_start), 1),
                               "vf_cand_ms": round(1000.0 * (t_cand - t_start), 1), "vf_rear_ms": round(rear_ms, 1), "vf_rear_ok": rear_ok,
                               "vf_heads_ms": round(heads_ms, 1), "vf_heads_missing": h_missing, "vf_cooldown_left": COOL.get(sid, 0), "vf_side_veto": veto_info, "vf_go_coc_veto": go_vetoed, "vf_coll": coll_info, "vf_head_safety": head_info, "vf_krule": krule_info, "vf_speed": speed_info, "vf_lk_cool": LKCOOL.get(sid, 0), **({"vf_q3": q3_log} if LOG_Q3 else {}),
                               "vf_force_default": FORCE_DEFAULT, "vf_margin": MARGIN, "vf_rule": RULE, "gate_noise_scale": NOISE_SCALE, "gate_seed": int(seed),
                               **({"vf_pred": [round(float(x), 4) for x in (rp - rp[cols.index((0, 1.0))])], "vf_guard_fired": fires} if rp is not None else {})})
                return xb[jp:jp + 1].contiguous(), log
            except Exception as e:  # never let the value function break a drive: the default candidate (or the stock sampler)
                print(json.dumps({"event": "vf_error", "error": repr(e)[:400]}), flush=True)
                if heads[0] is not None and sid is not None:
                    heads[0].pending.pop(sid, None)
                holder["k"] = 1.0; holder.pop("geo", None); holder.pop("speed", None)
                if xb is not None:
                    log = [{"step": k, "weight": float(pair_t[0][0] if k < 5 else pair_t[0][1])} for k in range(steps)]
                    log[0]["vf_error"] = repr(e)[:200]
                    return xb[0:1].contiguous(), log
                action, log = original_sample(context, command, scene_feature, policy if q3_mode else None, seed=seed, steps=steps,
                                              fixed_weight=fixed_weight if q3_mode else 0.5)   # q3 mode: the deployed Q3 sampler itself
                log[0]["vf_error"] = repr(e)[:200]
                return action, log

        modeling.prepare_forced_coc = prepare
        modeling.sample_with_policy = sample_vf
        print(json.dumps({"event": "vf_loaded", "model": VF_PATH, "pairs": pairs, "geo_types": geo_types, "rule": RULE, "kgrid": vf.kgrid, "margin": MARGIN, "force_default": FORCE_DEFAULT, "q3_mode": q3_mode, "n_out": vf.n_out, "gt_lambda": vf.gt_lambda,
                          "noise_scale": NOISE_SCALE, "n_models": vf.n_models, "cooldown": COOLDOWN, "side_veto": SIDE_VETO, "go_coc_veto": GO_COC_VETO, "lk_cooldown": LK_COOLDOWN, "coll_thr": COLL_THR, "agree": AGREE, "log_q3": LOG_Q3, "head_safety": HEAD_SAFETY, "krule": KRULE, "speed": SPEED}), flush=True)
        original_model = adaptive_model.AdaptivePrequantizedW8AlpamayoModel
        original_service = adaptive_service.AdaptiveCachingEgoDriverService
        nav_cls = navigating_service_class(original_service)

        class VfService(nav_cls):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                SERVICE[0] = self
                if VG1_ON and "EDGE_VETO" in VG1.RULES and getattr(self, "route_guard", None) is not None:
                    _install_edge_veto(self.route_guard)
                    print(json.dumps({"event": "vg1_edge_veto_installed"}), flush=True)

            async def submit_image_observation(self, request: Any, context: Any) -> Any:
                ci = request.camera_image
                if VM_ON and ci.logical_id in VMS.CAMS:
                    try:
                        vm_get().feed(str(request.session_uuid), ci.logical_id, int(ci.frame_end_us), bytes(ci.image_bytes))
                    except Exception as e:
                        print(json.dumps({"event": "vm_error", "where": "feed", "error": repr(e)[:300]}), flush=True)
                if use_heads and ci.logical_id in HR.ALL_CAMS:      # 10-25: the heads' cameras, last 3 s
                    HR.keep(str(request.session_uuid), ci.logical_id, int(ci.frame_end_us), bytes(ci.image_bytes))
                if ci.logical_id in REAR_CAMS:          # kept before the stock service acknowledges and drops unused cameras
                    with LOCK:
                        b = REAR_BUF.setdefault(str(request.session_uuid), {}).setdefault(ci.logical_id, {})
                        b[int(ci.frame_end_us)] = bytes(ci.image_bytes)
                        for t in sorted(b)[:-8]:
                            del b[t]
                return await super().submit_image_observation(request, context)

            async def submit_egomotion_observation(self, request: Any, context: Any) -> Any:
                response = await super().submit_egomotion_observation(request, context)
                if VG1_ON:
                    try:
                        if len(request.dynamic_states):
                            lv = request.dynamic_states[-1].linear_velocity
                            VG1.note_speed(str(request.session_uuid), math.hypot(lv.x, lv.y))
                    except Exception as e:
                        print(json.dumps({"event": "vg1_error", "where": "egomotion", "error": repr(e)[:300]}), flush=True)
                return response

            async def drive(self, request: Any, context: Any) -> Any:
                o_vm, vm_tick = None, False
                if VM_ON and VM_EVERY > 0:          # D401: the 0.4 s vision cadence of the longitudinal guard (D414: its decisions)
                    sid = str(request.session_uuid); n = VM_TICK.get(sid, 0); VM_TICK[sid] = n + 1
                    if n % VM_EVERY == 0:
                        vm_tick = True
                        try:
                            import asyncio
                            if VG1_ON:
                                v_vm = VG1.session(sid).v
                            else:
                                hp = np.asarray(holder.get("hist", np.zeros((0, 3))), np.float64)[:, :2]
                                v_vm = float(np.hypot(*(hp[-1] - hp[-3]))) / 0.2 if len(hp) >= 3 else None
                            def _vm_call():
                                t0 = time.perf_counter(); o = vm_get().predict(sid, v_vm)
                                if torch.cuda.is_available():
                                    torch.cuda.synchronize()
                                return o, 1000.0 * (time.perf_counter() - t0)
                            o_vm, ms = await asyncio.get_running_loop().run_in_executor(None, _vm_call)
                            print(json.dumps({"event": "vm", "where": "drive", "sid": sid, "tick": n, "ms": round(ms, 1), "ok": o_vm is not None,
                                              "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20) if torch.cuda.is_available() else None}), flush=True)
                        except Exception as e:
                            o_vm = None
                            print(json.dumps({"event": "vm_error", "where": "drive", "error": repr(e)[:300]}), flush=True)
                        if VG1_ON and VG1.EDGE_ON:          # 10-28: the near road-edge sides, before the route guard runs on this call
                            try:
                                VG1.note_edge(sid, o_vm, int(request.time_now_us))
                            except Exception as e:
                                print(json.dumps({"event": "vg1_error", "where": "edge", "error": repr(e)[:300]}), flush=True)
                response = await super().drive(request, context)
                if not VG1_ON:
                    return response
                sid = str(request.session_uuid); now = int(request.time_now_us)
                try:
                    g = self.route_guard; gs = g._session(sid) if g.active else None
                    car = route = None; tf_on = False
                    if gs is not None:
                        with gs.lock:
                            car, route, tf_on = gs.latest_pose, gs.route, bool(gs.tf_on)
                    VG1.note_coc(sid, RG_COC_TEXT(response))
                    poses = response.trajectory.poses
                    if len(poses) >= 3:
                        times = np.array([int(p.timestamp_us) for p in poses], dtype=np.int64)
                        xy = np.array([(p.pose.vec.x, p.pose.vec.y) for p in poses], dtype=np.float64); i0 = int(np.searchsorted(times, now))
                        k32 = min(i0 + 32, len(xy) - 1)
                        if SPEED != "fv2" and i0 < len(xy) - 1 and float(np.hypot(*(xy[k32] - xy[i0]))) >= 2.0:
                            LASTMOVE[sid] = xy[i0:].copy()             # a path to start a standing plan on (fv2c keeps its own when on, D417)
                        if vm_tick:
                            if o_vm is None:
                                VG1.clear(sid)
                            elif i0 < len(xy) - 1:
                                VG1.decide(sid, o_vm, now, car, route, xy[i0:], times[i0:], tf_on=tf_on)
                    return VG1.apply(sid, response, now, car, route, tf_on=tf_on,
                                     start_path_fn=(lambda: _vg1_start_path(sid, car, route, g)) if car is not None else None)
                except Exception as e:  # never break a drive: the plan as the route guard sent it
                    print(json.dumps({"event": "vg1_error", "where": "drive", "sid": sid, "t": now, "error": repr(e)[:400]}), flush=True)
                    return response

            async def close_session(self, request: Any, context: Any) -> Any:
                try:
                    return await super().close_session(request, context)
                finally:
                    with LOCK:
                        REAR_BUF.pop(str(request.session_uuid), None); HIST.pop(str(request.session_uuid), None)
                    with HR.LOCK:
                        HR.BUF.pop(str(request.session_uuid), None)
                    COOL.pop(str(request.session_uuid), None)
                    if heads[0] is not None:
                        heads[0].pending.pop(str(request.session_uuid), None)
                    if VM_ON and VM[0] is not None:
                        VM[0].drop(str(request.session_uuid))
                    VM_TICK.pop(str(request.session_uuid), None)
                    if VG1_ON:
                        VG1.drop(str(request.session_uuid))
                    LASTMOVE.pop(str(request.session_uuid), None)

        VfService.__name__ = nav_cls.__name__; VfService.__qualname__ = nav_cls.__qualname__
        adaptive_model.AdaptivePrequantizedW8AlpamayoModel = vf_class(B858Q3RouteAdaptiveModel)
        adaptive_service.AdaptiveCachingEgoDriverService = VfService
        try:
            return original_load_runtime(bundle_root, loop)
        finally:
            adaptive_model.AdaptivePrequantizedW8AlpamayoModel = original_model
            adaptive_service.AdaptiveCachingEgoDriverService = original_service

    base.load_runtime = load_runtime
    base.main()


if __name__ == "__main__":
    main()
