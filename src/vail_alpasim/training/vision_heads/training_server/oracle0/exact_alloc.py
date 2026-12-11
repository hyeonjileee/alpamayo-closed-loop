#!/usr/bin/env python3
"""Does the allocator setting change the driver's outputs? (VRAM check 10-29 16:2x) Same 6 decisions as the driver makes them (final image,
merged LoRA): CoC text + ppl + Q3 plan (+ weights), saved for a bitwise comparison between PYTORCH_CUDA_ALLOC_CONF unset / expandable_segments.
    python exact_alloc.py --rows rows_moments.parquet --out exact_<tag>.npz   (inside the image, cwd /work/sft)"""
import argparse, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/work/sft")
ap = argparse.ArgumentParser(); ap.add_argument("--rows", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
import pandas as pd, torch, lora as lora_mod
from gen_coc import Runner
run = Runner("cuda:0"); model = run.model; lora_mod.inject(model, rank=16, alpha=32.0)
lora_mod.load_state_dict(model, torch.load("/app/jm_sft/lora.pt", map_location="cpu")); lora_mod.merge_all_(model)
bm, modeling = run.bm, run.modeling; st = pd.read_parquet(a.rows).sample(6, random_state=2); cocs, plans, ws = [], [], []
for r in st.itertuples():
    mi = run.inputs(r.pack, int(r.t0_us), r.nav_text, 0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for seed in bm.GENERATION_SEEDS:
            bm._seed_everything(seed)
            text, ppl, extra = modeling.generate_coc(model, mi, seed=seed, top_p=bm.GENERATION_TOP_P, temperature=bm.GENERATION_TEMPERATURE, max_tokens=bm.GENERATION_MAX_TOKENS)
            coc = bm._clean_coc_text(text); ppl = float(ppl) if ppl is not None else math.nan
            if coc and math.isfinite(ppl) and ppl > 0 and int(extra.get("generated_token_count", 0)) > 0: break
        ctx = modeling.prepare_forced_coc(model, mi, coc, "cuda:0", max_tokens=bm.GENERATION_MAX_TOKENS)
        bm._seed_everything(bm.DIFFUSION_SEED)
        action, g = modeling.sample_with_policy(ctx, bm.q_command(r.nav_text), ppl, policy=run.policy, seed=bm.DIFFUSION_SEED, fixed_weight=1.0)
        xyz, _ = model.action_space.action_to_traj(action, ctx.history_xyz, ctx.history_rot)
    cocs.append(f"{coc}|{ppl!r}"); plans.append(xyz.detach().float().cpu().numpy().reshape(-1, 3)); ws.append([float(x["weight"]) for x in g])
np.savez(a.out, coc=np.array(cocs), plans=np.stack(plans), w=np.array(ws)); print("wrote", a.out, os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(unset)"))
