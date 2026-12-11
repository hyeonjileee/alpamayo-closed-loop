#!/usr/bin/env python3
"""Train the action expert with LoRA so that, mixed by the frozen Q3, it follows the GT.
Runs inside the submission image. Korean walk-through: TRAIN.md §4.2; decision record: D57.

What is deployed (and therefore what is trained)
------------------------------------------------
Alpamayo 1.5 W8 + CoC-CFG B858 Q3 makes one plan per call like this:

    x_0 = noise (seed 42, always the same in the driver)
    for k in 0..9:                                  t_k = k/10, dt = 0.1
        v_coc    = expert(x_k, t_k | prompt + CoC)   two branches of the same expert
        v_prompt = expert(x_k, t_k | prompt only)
        w_k      = Q3(state(k, x_k, v_coc, v_prompt, w_{k-1}))   w in {0.25, 0.5, ..., 2.0}
        x_{k+1}  = x_k + dt * (v_prompt + w_k * (v_coc - v_prompt))
    plan = x_10   (64 accelerations / curvatures = 6.4 s)

Only the expert is trained (LoRA on its 252 Linears). The VLM, hence the CoC, and Q3
are frozen. Q3 is not a fixed table: it reads the two branch velocities (their cosine,
difference, statistics) at every step, so its choice of w depends on the expert.

Why Q3 is inside the loss (D57)
----------------------------------------------------
The first pilot trained each branch toward the GT on its own (method A, `fm_branches`,
Q3 not in the loss). On 1,000 validation states, normal-driving 1.6 s error:

                          before   after (lr 2e-4)
    mixed by Q3            0.350    0.373    worse
    fixed w = 1.0          0.365    0.358    not worse
    fixed w = 0.5          0.385    0.382    not worse

The expert itself did not get worse; expert + Q3 did. Changing the expert changes what
Q3 sees, and Q3's choices stop fitting. So the expert is trained on the quantity that
is actually deployed - the Q3-mixed velocity, with w chosen by Q3 live on the current
expert (not a w recorded from the old expert) - so expert and Q3 fit each other.
This is one half of an alternating fit: here Q3 is frozen and the expert adapts; at the
very end Q is retrained on the final expert (D30), and the final 441 comparison keeps
new Q / Q3 / fixed w and submits the best (D26, D27).

How one training state is used
------------------------------
  1. One VLM prefill on the state's inputs (prepare_forced_coc builds both branch caches).
  2. Roll the deployed sampler once without gradients (`onpolicy_states`): 10 Euler steps,
     Q3 picks w at every step, previous w starts at 1.0, exactly as the driver. The start
     noise is the driver's seed-42 noise with probability --seed42-frac (0.5), otherwise
     random, so the deployed path is trained without memorising one noise.
  3. Pick --chain-draws (2) of the 10 steps uniformly, without replacement. Over many
     states every step is trained equally often (an unbiased estimate of the 10-step sum),
     the same way diffusion / flow matching train one random t per example (DDPM; flow
     matching; pi0 and the Alpamayo recipe draw t from a Beta). Methods that roll the
     sampler first also train a subset of steps (ReFL: one random late step and its
     predicted end point; DDPO: a timestep fraction; DRaFT-K: the last K). Training all
     10 would cost ~2x per state on 10 strongly correlated samples (same images, same GT);
     more distinct states are worth more.
  4. At each picked step: both branch velocities with gradients, mixed with Q3's w, loss
     against the target below, backward. 8 states per optimiser step per GPU.

Two ways to define "toward the GT" (--objective, compared in pilot round 1)
---------------------------------------------------------------------------
Chosen: q3_fm (D59). Open-loop the two were tied (1.6 s error 0.354 vs 0.349, SE 0.009), but
closed-loop on 173 validation scenes q3_fm scored 0.717 (133 passes) against 0.643 (121) before
SFT, while q3_onpolicy scored 0.617 (116). Full write-up: Q3_FM.md.

  q3_onpolicy  point  = the state x_k the sampler actually visited
               target = (a - x_k) / (1 - t_k), the constant velocity that ends on the GT
               loss   = |x_k + (1 - t_k) v_mix - a|^2 with --step-weight endpoint, i.e.
                        the error of the end point predicted from that step. With the plain
                        velocity MSE the last two steps (1 - t = 0.1-0.2) were 10-200x the
                        others in the smoke test and would dominate.
               + trains on exactly the deployed states (no gap between train and use)
               - the visited point does not depend on the GT, so similar scenes with
                 different human answers pull the same point different ways and the
                 plan drifts to their average (best L2, but "between two choices")
  q3_fm        point  = t_k a + (1 - t_k) x_0 on the straight path from the chain's own
                        start noise to the GT (the official flow-matching path)
               target = a - x_0;  w = Q3 at that point with the rollout's previous w
               + the Q3-mixed velocity learns the flow-matching field, so the plan stays
                 one plausible human trajectory instead of the average
               - the training points are near, not on, the path the sampler walks
  At step 0 both are identical (the point is the start noise); the smoke test confirmed
  equal losses there. Open-loop L2 favours q3_onpolicy; the final judge is the 441
  closed-loop.

  --anchor (0.25) adds each branch's own loss toward the same target. It keeps both
  branches near the GT individually, so the expert is not tied only to Q3's usual w
  (0.25-0.5): a retrained Q or a fixed w still gets a sensible plan.

  fm_branches (method A, D27) is kept for reference: each branch toward the GT on the
  official path, t = 0.999 - 0.999 Beta(1.5, 1), --k-draws per state, Q3 not used.

How long, and what the loss sees per channel (SFT v1 review -> v2, D66-D67)
---------------------------------------------------------------------------
The 17 h main run (3,499 updates of 32) lost the lateral gain of the short runs. On 1,000 states
the 3 s lateral error at GT speed >= 72 km/h went 0.51 -> 0.79 m on validation and 0.62 -> 1.03 m
on states it had trained on (pilot d: 0.51 -> 0.34; main checkpoint 900: 0.51 -> 0.44): it is not
memorisation, the objective itself trades lateral precision at speed away while the loss keeps
falling. One reason: the loss is an MSE on the NORMALIZED action (accel / 0.68 m/s^2, curvature /
0.026 1/m). A curvature error turns into a lateral position error ~ v^2 t^2 / 2, so one unit of
curvature error moves the plan 24x more than one unit of acceleration error at 90 km/h (equal at
18 km/h). Measured on 96 training states (lr-0 probes, D67): the curvature share of the base model's
loss is 20 % below 36 km/h, 4 % at 36-72 and 0.2 % above 72 km/h. With training the acceleration loss
fell to x0.83 / 0.62 / 0.47 (pilot d / main 900 / main 3300) and the curvature loss below 72 km/h fell
too, but above 72 km/h the curvature loss went x0.95 / 1.43 / 1.22: the only term that got worse is
one the loss barely sees.
  --curv-speed-ref R  multiplies the curvature loss by clamp((v / R)^2, 1, --curv-speed-max) with
                      v = GT mean speed over 1.6 s. SFT v2 uses R = 5 m/s, max 25: x4 at 36 km/h,
                      x9 at 54, x16 at 72, x25 from 90
  --curv-weight k     constant curvature weight (not used so far)
  short training      v2 trains 500 updates with the learning rate decayed to the end and picks the
                      checkpoint by lateral error (overall, plain driving, >= 72 km/h), not by the
                      overall 1.6 s error that hid the lateral loss in v1.
  --log-samples       per-sample speed and per-channel loss (samples.r<rank>.jsonl)
  --init-lora         start from a checkpoint (with --lr 0: measure a checkpoint's per-channel loss)

Data, weights, precision, GPUs
------------------------------
  - Inputs come from data.Inputs (the runtime's image cache + route prompt, verified
    bitwise against the driver in gen_coc.py --verify); CoC is the one the frozen model
    generated for that state (gen_coc.py). Labels: GT future through the model's own
    action conversion (runtime_io.gt_action).
  - Fixed per-state sampling weights from the manifest (build_manifest.py: weak and wrong
    states get half of the draws). The weights are then rescaled so the share of GT
    acceleration bins (< -1.5, -1.5..-0.5, +-0.5, 0.5..1.5, > 1.5 m/s^2) in the selected
    subset matches validation: the first pilot drew -0.10 m/s^2 on average against -0.04
    and learned to plan ~0.1 m slower over 1.6 s (D57). --no-accel-balance turns it off.
  - LoRA weights fp32, compute bf16 under the runtime's autocast. Merged into the expert
    at driver load (deploy/), so the deployed model has the original size and speed.
  - Multi-GPU: torchrun, one model per GPU, LoRA gradients all-reduced by hand (no DDP
    wrapper: it would broadcast the INT8 tensor-subclass weights at start).
  - Measured: ~2.2-2.5 s per state on one RTX 5090 (method A: 1.38 s), 18.4 GB.

    # one GPU (pilot arm)
    python train.py --manifest M.parquet --subset pilot_train --out <SFT_ROOT>/runs/pilot_a \
        --samples 4000 --lr 1e-4 --objective q3_onpolicy --step-weight endpoint
    # four GPUs
    torchrun --nproc_per_node 4 train.py --manifest M.parquet --out <SFT_ROOT>/runs/main \
        --samples 111988 --objective q3_fm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

import data
import lora as lora_mod
import runtime_io


def flow_batch(action: torch.Tensor, gen: torch.Generator) -> dict:
    beta = torch.distributions.beta.Beta(torch.tensor(1.5), torch.tensor(1.0))
    t = (0.999 - 0.999 * beta.sample((action.shape[0],))).to(action.device, action.dtype)
    while t.dim() < action.dim():
        t = t.unsqueeze(-1)
    noise = torch.randn(action.shape, device=action.device, dtype=action.dtype, generator=gen)
    return {"x_t": t * action + (1 - t) * noise, "t": t, "target": action - noise}


@torch.no_grad()
def onpolicy_states(context, policy, modeling, bm, nav: str, ppl: float, gen, args, device, dtype):
    """Roll the deployed sampler exactly as B858 inference does (10 Euler steps, Q3 picks
    w from the same state features, previous weight starts at 1.0) and return
    `chain_draws` of the visited states (step, x, t, w, previous w, start noise) to train on.
    No gradients here: the rollout only decides where (q3_onpolicy) or with which w and
    previous w (q3_fm) the expert is trained."""
    shape_x = (1, *context.model.diffusion.x_dims)
    if random.random() < args.seed42_frac:  # the deployed driver always starts from seed-42 noise
        g = torch.Generator(device=device).manual_seed(42)
        x = torch.randn(shape_x, device=device, generator=g)
    else:
        x = torch.randn(shape_x, device=device, generator=gen)
    x0 = x.clone().float()
    steps = 10
    time_grid = torch.linspace(0.0, 1.0, steps + 1, device=device)
    tshape = (1,) + (1,) * len(context.model.diffusion.x_dims)
    command, previous, visited = bm.q_command(nav), 1.0, []
    for k in range(steps):
        t = time_grid[k].view(tshape)
        dt = (time_grid[k + 1] - time_grid[k]).view(tshape)
        with torch.autocast("cuda", dtype=dtype):
            vc = runtime_io.velocity(context, x, t, "coc")
            vp = runtime_io.velocity(context, x, t, "prompt")
        state = modeling.make_state(command, k, steps, float(time_grid[k]), float(time_grid[k + 1] - time_grid[k]),
                                    1.0, previous, x, vc, vp)
        w, _ = policy.select(ppl, state)
        visited.append((k, x.clone().float(), t.float(), float(w), previous, x0))
        x = (x + dt.to(vp.dtype) * modeling.guided_velocity(vc, vp, w)).detach()
        previous = w
    return random.sample(visited, min(args.chain_draws, steps))


def draw_order(weights: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n draws with probability ∝ weight (systematic sampling, then shuffled)."""
    rng = np.random.default_rng(seed)
    p = weights / weights.sum()
    cum = np.cumsum(p) * n
    picks = np.searchsorted(cum, rng.random() + np.arange(n), side="right")
    picks = np.minimum(picks, len(weights) - 1)
    rng.shuffle(picks)
    return picks


class Prefetch:
    """CPU input preparation (JPEG decode, image processor, labels) in threads."""

    def __init__(self, inputs: data.Inputs, rows, coc_dir: Path, slack: int, threads: int = 4, depth: int = 8):
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.inputs, self.rows, self.coc_dir, self.slack = inputs, rows, coc_dir, slack
        self.idx = iter(range(len(rows)))
        self.lock = threading.Lock()
        self.cocs: dict[str, dict] = {}
        for _ in range(threads):
            threading.Thread(target=self._work, daemon=True).start()

    def _coc(self, scene: str, t0: int) -> str:
        with self.lock:
            if scene not in self.cocs:
                self.cocs[scene] = data.coc_table(self.coc_dir, scene)
                if len(self.cocs) > 256:
                    self.cocs.pop(next(iter(self.cocs)))
            return self.cocs[scene][t0]["coc"]

    def _work(self):
        while True:
            with self.lock:
                i = next(self.idx, None)
            if i is None:
                self.q.put(None)
                return
            r = self.rows[i]
            try:
                mi = self.inputs.make(r["pack"], int(r["t0_us"]), r["nav_text"], self.slack, with_label=True)
                mi["coc"] = self._coc(r["scene_id"], int(r["t0_us"]))
                mi["ppl"] = self.cocs[r["scene_id"]][int(r["t0_us"])]["ppl"]
                mi["nav"] = r["nav_text"]
                tags = r.get("tags")
                mi["plain"] = not (tags.strip() if isinstance(tags, str) else "")  # no situation tag at all
                mi["row"] = i
                self.q.put(mi)
            except Exception as e:  # missing CoC, unreadable frame: skip, but say so
                self.q.put({"error": repr(e)[:300], "row": i})

    def __iter__(self):
        done = 0
        while True:
            item = self.q.get()
            if item is None:
                done += 1
                if done == 4:
                    return
                continue
            yield item


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--coc-dir", type=Path, default=Path("<SFT_ROOT>/coc"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subset", default="train", help="train | pilot_train | val | pilot_val")
    ap.add_argument("--samples", type=int, required=True, help="total samples drawn (all GPUs)")
    ap.add_argument("--batch", type=int, default=8, help="samples per GPU per optimiser step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="default 2 x rank")
    ap.add_argument("--k-draws", type=int, default=4)
    ap.add_argument("--uncond", type=float, default=0.5,
                    help="share of draws on the prompt-only branch. Q3 picks w=0.5 or 0.25 in 87 %% of decisions, so the "
                         "prompt-only branch weighs as much as the CoC branch in the deployed output (D53)")
    ap.add_argument("--early-weight", type=float, default=1.0, help="loss weight of the first 16 of 64 steps")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=200, help="optimiser steps")
    ap.add_argument("--pose-slack", type=int, default=None, help="default: <SFT_ROOT>/coc/POSE_SLACK")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uniform", action="store_true", help="ignore manifest weights (pilot check of the weighting)")
    ap.add_argument("--no-accel-balance", action="store_true", help="do not match the acceleration mix to validation")
    ap.add_argument("--weight-mix", type=float, default=1.0,
                    help="SFT v2 (D66): w = (1 - x) + x * manifest weight; 1 = manifest weights, 0 = uniform. In pilot round 2 "
                         "uniform weights gave lower lateral error than the weak-state weights in most situations")
    ap.add_argument("--attn-lr-mult", type=float, default=1.0,
                    help="SFT v2: learning-rate multiplier for the attention LoRAs (q/k/v/o); in the main run they moved "
                         "5-6x more than in pilot d, the MLP ones 2.6-3.8x")
    ap.add_argument("--keep-weight", type=float, default=0.0,
                    help="SFT v2: weight of a loss that keeps the Q3-mixed curvature (lateral) output close to the original "
                         "model's on --keep-on states (the main run lost 41%% of lateral precision on plain driving)")
    ap.add_argument("--keep-on", choices=["plain", "all"], default="plain", help="plain = states without any situation tag")
    ap.add_argument("--curv-weight", type=float, default=1.0,
                    help="q3 objectives: loss weight of action channel 1 (curvature = lateral) vs channel 0 (acceleration)")
    ap.add_argument("--curv-speed-ref", type=float, default=0.0,
                    help="q3 objectives: also multiply the curvature weight by clamp((v / ref)^2, 1, --curv-speed-max), "
                         "v = GT mean speed over 1.6 s in m/s (0 = off). A curvature error turns into a lateral position "
                         "error ~ v^2, so the normalized loss under-weights lateral precision at speed")
    ap.add_argument("--curv-speed-max", type=float, default=6.0)
    ap.add_argument("--log-samples", action="store_true",
                    help="one row per trained sampler step in samples.r<rank>.jsonl (speed, per-channel loss)")
    ap.add_argument("--init-lora", type=Path, default=None,
                    help="start from this LoRA (with --lr 0: measure the per-channel loss of a checkpoint)")
    ap.add_argument("--objective", choices=["fm_branches", "q3_onpolicy", "q3_fm"], default="q3_onpolicy",
                    help="fm_branches: each CFG branch to GT on the straight-line path (method A). "
                         "q3_onpolicy: roll the deployed 10-step sampler with Q3, train the Q3-mixed velocity "
                         "at the states it visits toward the GT (D57, user decision: Q3 in training). "
                         "q3_fm: same Q3 rollout and w, but trained on the flow-matching straight path from the "
                         "chain's start noise (keeps the output a sample of the GT distribution, not its mean)")
    ap.add_argument("--step-weight", choices=["velocity", "endpoint"], default="velocity",
                    help="q3_onpolicy: velocity = plain MSE on the velocity; endpoint = MSE of the predicted end point "
                         "x + (1-t) v, i.e. velocity MSE x (1-t)^2, so late steps do not dominate")
    ap.add_argument("--chain-draws", type=int, default=2, help="q3_onpolicy: sampler steps trained per sample")
    ap.add_argument("--anchor", type=float, default=0.25,
                    help="q3_onpolicy: weight of the per-branch loss that keeps each branch near the GT too")
    ap.add_argument("--seed42-frac", type=float, default=0.5,
                    help="q3_onpolicy: share of chains started from the deployed initial noise (seed 42)")
    args = ap.parse_args()

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local}"
    torch.cuda.set_device(local)
    if world > 1:
        torch.distributed.init_process_group("nccl")
    alpha = args.alpha or 2.0 * args.rank
    slack = args.pose_slack if args.pose_slack is not None else int(Path("<SFT_ROOT>/coc/POSE_SLACK").read_text().strip() or 0)

    import pandas as pd
    from q2b04 import modeling
    full = pd.read_parquet(args.manifest)
    man = data.select_subset(full, args.subset)
    weights = np.ones(len(man)) if args.uniform else man["weight"].to_numpy(float)
    if not args.uniform and args.weight_mix != 1.0:
        weights = (1.0 - args.weight_mix) + args.weight_mix * weights
    accel_fix = {}
    if not args.no_accel_balance and "accel_1p6" in man:
        # D57: the share of braking / cruising / accelerating moments the model sees must
        # match validation, whatever the subset (the 300 pilot scenes alone lean to braking)
        edges = [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf]
        val_bins = pd.cut(full.loc[full.split == "val", "accel_1p6"], edges, labels=False)
        bins = pd.cut(man["accel_1p6"], edges, labels=False).to_numpy()
        for b in range(len(edges) - 1):
            idx = bins == b
            want = float((val_bins == b).mean())
            have = weights[idx].sum() / weights.sum()
            if have > 0:
                weights[idx] *= want / have
                accel_fix[b] = round(want / have, 3)
    order = draw_order(weights, args.samples, args.seed)
    drawn_accel = float(man["accel_1p6"].to_numpy()[order].mean()) if "accel_1p6" in man else None
    order = order[rank::world]
    rows = man.iloc[order][["scene_id", "t0_us", "pack", "nav_text", "tags"]].to_dict("records")

    model = runtime_io.load_model(device)
    processor = runtime_io.load_processor(model)
    inputs = data.Inputs(processor, model.tokenizer)
    policy = bm = None
    if args.objective in ("q3_onpolicy", "q3_fm"):
        import jm_b858q3_runtime.model as bm  # also patches q2b04.modeling.make_state like the driver
        ckpts, _ = bm.validate_q_root(Path("/app/jm_b858q3/checkpoints/b858_q3"))
        policy = bm.Float32QEnsemblePolicy(ckpts, device=torch.device(device), action_penalty=0.0)
    names = lora_mod.inject(model, rank=args.rank, alpha=alpha)
    if args.init_lora is not None:
        lora_mod.load_state_dict(model, torch.load(args.init_lora, map_location="cpu"))
    trainable, total = lora_mod.freeze_except_lora(model)
    params = lora_mod.parameters(model)
    attn = [p for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B")) and ".self_attn." in n]
    other = [p for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B")) and ".self_attn." not in n]
    opt = torch.optim.AdamW([{"params": other, "lr": args.lr}, {"params": attn, "lr": args.lr * args.attn_lr_mult}],
                            lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    steps = math.ceil(len(rows) / args.batch)
    warm = max(1, int(args.warmup_frac * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (
        args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, steps - warm))))))
    n_uncond = int(round(args.k_draws * args.uncond))
    branches = ["prompt"] * n_uncond + ["coc"] * (args.k_draws - n_uncond)
    tw = torch.ones(data.N_FUTURE, device=device)
    tw[:16] = args.early_weight
    tw = tw / tw.mean()
    cw = torch.tensor([1.0, args.curv_weight], device=device)  # (accel, curvature) loss weights

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "args.json").write_text(json.dumps({**vars(args), "alpha": alpha, "pose_slack": slack,
                                                         "world": world}, indent=1, default=str))
    log = (args.out / "train.jsonl").open("a") if rank == 0 else None
    if args.log_samples:  # every rank writes its own file; rank 0 may not have created the folder yet (10-09 01:37 B32 failure)
        args.out.mkdir(parents=True, exist_ok=True)
    slog = (args.out / f"samples.r{rank}.jsonl").open("a") if args.log_samples else None

    def note(**kw):
        if log:
            print(json.dumps(kw), file=log, flush=True)

    note(event="start", lora_linears=len(names), trainable=trainable, total=total, rows=len(man),
         draws_per_gpu=len(rows), steps=steps, objective=args.objective,
         branches=branches if args.objective == "fm_branches" else None,
         chain_draws=args.chain_draws if args.objective != "fm_branches" else None, anchor=args.anchor, world=world,
         accel_balance=accel_fix, drawn_mean_accel=drawn_accel)
    random.seed(args.seed * 1000 + rank)
    gen = torch.Generator(device=device).manual_seed(args.seed * 1000 + rank)
    torch.manual_seed(args.seed * 1000 + rank)
    dtype = torch.bfloat16
    seen, step, t0 = 0, 0, time.monotonic()
    acc = {"loss": 0.0, "coc": 0.0, "prompt": 0.0, "n": 0, "errors": 0, "by_k": {}, "w": [], "ch": [], "keep": []}
    opt.zero_grad(set_to_none=True)
    for item in Prefetch(inputs, rows, args.coc_dir, slack):
        if "error" in item:
            acc["errors"] += 1
            note(event="input_error", **item)
            continue
        fx, fr = item.pop("future_xyz"), item.pop("future_rot")
        coc = item.pop("coc")
        ppl, nav = item.pop("ppl"), item.pop("nav")
        plain = item.pop("plain", False)
        row = rows[item.pop("row")]
        v_gt = float(torch.linalg.norm(fx.reshape(-1, fx.shape[-1])[15, :2])) / 1.6  # GT mean speed over the first 1.6 s (m/s); fx is (1, 64, 3)
        cw_s = cw.clone()
        if args.curv_speed_ref > 0:
            cw_s[1] *= min(args.curv_speed_max, max(1.0, (v_gt / args.curv_speed_ref) ** 2))
        mi = inputs.helper.to_device(item, device)
        context = modeling.prepare_forced_coc(model, mi, coc, device, max_tokens=128)
        action = runtime_io.gt_action(model, mi["ego_history_xyz"], mi["ego_history_rot"],
                                      fx.to(device), fr.to(device)).to(dtype)
        if args.objective == "fm_branches":
            for b in branches:
                fb = flow_batch(action, gen)
                with torch.autocast("cuda", dtype=dtype):
                    v = runtime_io.velocity(context, fb["x_t"], fb["t"], b)
                err = (v.float() - fb["target"].float()) ** 2  # (1, 64, 2)
                loss = (err * tw[None, :, None]).mean() / (len(branches) * args.batch)
                loss.backward()
                val = float(loss.detach()) * len(branches) * args.batch
                acc["loss"] += val / len(branches)
                acc[b] += val
        else:
            for k, x_k, t_k, w_k, prev_k, x0 in onpolicy_states(context, policy, modeling, bm, nav, ppl, gen, args,
                                                                  device, dtype):
                a32 = action.float()
                if args.objective == "q3_fm":
                    x_k = t_k * a32 + (1 - t_k) * x0
                    target = a32 - x0
                else:
                    target = (a32 - x_k) / (1.0 - t_k)  # constant velocity that ends on the GT at t = 1
                with torch.autocast("cuda", dtype=dtype):
                    vc = runtime_io.velocity(context, x_k, t_k, "coc")
                    vp = runtime_io.velocity(context, x_k, t_k, "prompt")
                if args.objective == "q3_fm":  # Q3's choice at this state, with the deployed previous weight
                    with torch.no_grad():
                        st = modeling.make_state(bm.q_command(nav), k, 10, float(t_k.flatten()[0]), 0.1, 1.0, prev_k,
                                                 x_k, vc.detach(), vp.detach())
                        w_k = float(policy.select(ppl, st)[0])
                vmix = vp.float() + w_k * (vc.float() - vp.float())
                sw = float(1 - t_k.flatten()[0]) ** 2 if args.step_weight == "endpoint" else 1.0
                def mse(v):
                    return sw * (((v.float() - target) ** 2) * tw[None, :, None] * cw_s).mean()
                l_mix, l_c, l_p = mse(vmix), mse(vc), mse(vp)
                l_keep = torch.zeros((), device=vmix.device)
                if args.keep_weight > 0 and (plain or args.keep_on == "all"):
                    with torch.no_grad(), lora_mod.lora_disabled(), torch.autocast("cuda", dtype=dtype):
                        vc0 = runtime_io.velocity(context, x_k, t_k, "coc")
                        vp0 = runtime_io.velocity(context, x_k, t_k, "prompt")
                    vmix0 = vp0.float() + w_k * (vc0.float() - vp0.float())
                    l_keep = sw * (((vmix[..., 1] - vmix0[..., 1]) ** 2) * tw[None, :]).mean()  # channel 1 = curvature
                    acc["keep"].append(float(l_keep.detach()))
                loss = (l_mix + args.anchor * 0.5 * (l_c + l_p) + args.keep_weight * l_keep) / (args.chain_draws * args.batch)
                loss.backward()
                with torch.no_grad():  # channel 0 = acceleration (longitudinal), 1 = curvature (lateral)
                    acc["ch"].append((sw * ((vmix.float() - target) ** 2 * tw[None, :, None]).mean(dim=(0, 1))).tolist())
                if slog:
                    print(json.dumps({"scene_id": row["scene_id"], "t0_us": int(row["t0_us"]), "tags": row["tags"], "v": round(v_gt, 2),
                                      "k": k, "t": round(float(t_k.flatten()[0]), 3), "w": float(w_k), "l_accel": round(acc["ch"][-1][0], 5),
                                      "l_curv": round(acc["ch"][-1][1], 5), "cw": round(float(cw_s[1]), 3)}), file=slog, flush=True)
                acc["by_k"][k] = acc["by_k"].get(k, []) + [round(float(l_mix.detach()) / sw, 4)]
                acc["w"].append(w_k)
                acc["loss"] += float(l_mix.detach()) / args.chain_draws
                acc["coc"] += float(l_c.detach())
                acc["prompt"] += float(l_p.detach())
        acc["n"] += 1
        seen += 1
        del context, mi
        if seen % args.batch == 0:
            if world > 1:
                for p in params:
                    if p.grad is not None:
                        torch.distributed.all_reduce(p.grad)
                        p.grad /= world
            grad = torch.nn.utils.clip_grad_norm_(params, args.clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            n = max(1, acc["n"])
            note(event="step", step=step, seen=seen * world, loss=round(acc["loss"] / n, 5),
                 loss_coc=round(acc["coc"] / max(1, n * (len(branches) - n_uncond if args.objective == "fm_branches" else args.chain_draws)), 5),
                 loss_prompt=round(acc["prompt"] / max(1, n * (n_uncond if args.objective == "fm_branches" else args.chain_draws)), 5),
                 grad_norm=round(float(grad), 4), lr=round(sched.get_last_lr()[0], 8),
                 sec_per_sample=round((time.monotonic() - t0) / seen, 2), input_errors=acc["errors"],
                 vel_mse_by_step={k: round(float(np.mean(v)), 4) for k, v in sorted(acc["by_k"].items())} or None,
                 mean_w=round(float(np.mean(acc["w"])), 3) if acc["w"] else None,
                 loss_accel=round(float(np.mean([c[0] for c in acc["ch"]])), 5) if acc["ch"] else None,
                 loss_curv=round(float(np.mean([c[1] for c in acc["ch"]])), 5) if acc["ch"] else None,
                 loss_keep=round(float(np.mean(acc["keep"])), 6) if acc["keep"] else None)
            acc = {"loss": 0.0, "coc": 0.0, "prompt": 0.0, "n": 0, "errors": acc["errors"], "by_k": {}, "w": [], "ch": [], "keep": []}
            if rank == 0 and step % args.save_every == 0:
                torch.save(lora_mod.state_dict(model), args.out / f"lora_step{step}.pt")
    if world > 1:
        torch.distributed.barrier()
    if rank == 0:
        torch.save(lora_mod.state_dict(model), args.out / "lora_final.pt")
        note(event="done", steps=step, seen=seen * world, wall_s=round(time.monotonic() - t0, 1))
        print(f"saved {args.out / 'lora_final.pt'}")
    if world > 1:
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
