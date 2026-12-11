#!/usr/bin/env python3
"""Step 0 of the risk-head plan: at the decision moments before the development drives'
failures (moments.py), the candidate plans the deployed model can make there, exactly as the driver makes them (sft/gen_coc.py Runner:
the submission model + the G1 225 LoRA, the runtime's input assembly, forced-CoC prefill, the deployed Q3 policy per flow step):
  seeds  the logged CoC, Q3, diffusion seeds SEEDS (42 = the deployed one first)  - what more noise samples give
  cocs   only with --coc-seeds (off by default since 10-29 15:1x: an extra CoC per decision does not fit the time / VRAM limits): new CoCs from the generation seeds (the driver's
         own fallback seeds COC_SEEDS_ALL, same top-p / temperature), each with Q3 and diffusion seed 42
Plans are the model's raw output in the t0 rig frame (64 poses, 0.1-6.4 s), before the route guard. A check re-samples seed 42 at the end
of every state from the same prefill: if the prefill is not reused cleanly the state is re-prepared per seed.
Runs inside the image:  python gen.py --lora L --rows rows_moments_s0.parquet --out gen_s0.npz"""
from __future__ import annotations
import argparse, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/work/sft")

SEEDS = [42] + list(range(1, 16))
COC_SEEDS_ALL = (123, 1042, 2042, 3042)     # --coc-seeds all


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--lora", type=Path, required=True); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--rows", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--coc-seeds", default="", help="comma list or 'all' (default: none = noise only)")
    args = ap.parse_args()
    coc_seeds = list(COC_SEEDS_ALL) if args.coc_seeds == "all" else [int(x) for x in args.coc_seeds.split(",") if x]
    import pandas as pd, torch, lora as lora_mod
    from gen_coc import Runner
    slack = int(Path("<SFT_ROOT>/coc/POSE_SLACK").read_text().strip() or 0)
    st = pd.read_parquet(args.rows)
    if args.limit: st = st.head(args.limit)
    run = Runner("cuda:0"); lora_mod.inject(run.model, rank=args.rank, alpha=2.0 * args.rank); lora_mod.load_state_dict(run.model, torch.load(args.lora, map_location="cpu"))
    bm, modeling, model = run.bm, run.modeling, run.model

    def plan_of(ctx, nav, ppl, seed):
        bm._seed_everything(seed)
        action, guidance = modeling.sample_with_policy(ctx, bm.q_command(nav), ppl, policy=run.policy, seed=seed, fixed_weight=1.0)
        xyz, _ = model.action_space.action_to_traj(action, ctx.history_xyz, ctx.history_rot)
        return xyz.detach().float().cpu().numpy().reshape(-1, 3).astype(np.float32), [float(g["weight"]) for g in guidance]

    keys, P_seed, W_seed, P_coc, W_coc, coc_txt, coc_ppl, coc_tok, recheck = [], [], [], [], [], [], [], [], []
    reuse = None; t0w = time.time()
    for i, r in enumerate(st.itertuples()):
        mi = run.inputs(r.pack, int(r.t0_us), r.nav_text, slack)
        with torch.no_grad(), torch.autocast(run.device.type, dtype=torch.bfloat16):
            prep = lambda c: modeling.prepare_forced_coc(model, mi, c, str(run.device), max_tokens=bm.GENERATION_MAX_TOKENS)
            ctx = prep(r.coc); ps, ws = [], []
            for s in SEEDS:
                if reuse is False and s != SEEDS[0]: ctx = prep(r.coc)
                p, w = plan_of(ctx, r.nav_text, float(r.ppl), s); ps.append(p); ws.append(w)
            if reuse is not False:                 # the same prefill sampled again with seed 42 must give the same plan
                p42, _ = plan_of(ctx, r.nav_text, float(r.ppl), SEEDS[0]); d = float(np.abs(p42 - ps[0]).max()); recheck.append(d)
                if reuse is None:
                    reuse = d < 1e-4
                    print(f"prefill reuse check: max |seed-42 replay - first| = {d:.2e} -> {'reuse' if reuse else 're-prepare per seed'}", flush=True)
                    if not reuse:                  # redo this state's seeds with a fresh prefill each
                        ps, ws = [], []
                        for s in SEEDS:
                            ctx = prep(r.coc); p, w = plan_of(ctx, r.nav_text, float(r.ppl), s); ps.append(p); ws.append(w)
            pc, wc, tx, pp, tk = [], [], [], [], []
            for cs in coc_seeds:
                bm._seed_everything(cs)
                text, ppl2, extra = modeling.generate_coc(model, mi, seed=cs, top_p=bm.GENERATION_TOP_P, temperature=bm.GENERATION_TEMPERATURE,
                                                          max_tokens=bm.GENERATION_MAX_TOKENS)
                coc2 = bm._clean_coc_text(text); ppl2 = float(ppl2) if ppl2 is not None else math.nan; ntok = int(extra.get("generated_token_count", 0))
                if not (coc2 and math.isfinite(ppl2) and ppl2 > 0 and ntok > 0):
                    pc.append(np.full((64, 3), np.nan, np.float32)); wc.append([math.nan] * 10); tx.append(""); pp.append(math.nan); tk.append(0); continue
                c2 = prep(coc2); p, w = plan_of(c2, r.nav_text, ppl2, SEEDS[0]); del c2
                pc.append(p); wc.append(w); tx.append(coc2); pp.append(ppl2); tk.append(ntok)
        keys.append(r.key); P_seed.append(np.stack(ps)); W_seed.append(np.array(ws, np.float32))
        P_coc.append(np.stack(pc) if pc else np.zeros((0, 64, 3), np.float32)); W_coc.append(np.array(wc, np.float32) if wc else np.zeros((0, 10), np.float32))
        coc_txt.append(tx); coc_ppl.append(pp); coc_tok.append(tk)
        del ctx, mi
        if i % 10 == 0:
            torch.cuda.empty_cache()
            print(f"{i + 1}/{len(st)} states, {(time.time() - t0w) / (i + 1):.1f} s/state, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
                  + (f"; new CoCs differing from the logged one {sum(t != r.coc and t != '' for t in tx)}/{len(tx)}" if coc_seeds else ""), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, key=np.array(keys), seeds=np.array(SEEDS), coc_seeds=np.array(coc_seeds, np.int64), plans_seed=np.stack(P_seed), w_seed=np.stack(W_seed),
                        plans_coc=np.stack(P_coc), w_coc=np.stack(W_coc), coc_text=np.array(coc_txt, dtype=object), coc_ppl=np.array(coc_ppl, np.float32),
                        coc_tokens=np.array(coc_tok, np.int32), recheck=np.array(recheck, np.float32))
    print(f"wrote {args.out}: {len(keys)} states, {(time.time() - t0w) / 60:.1f} min, prefill reuse {reuse}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
