# VF + guard v5e (only if the user adopts v5e; from <SRV>-0c 10-24 21:5x, D342)

- The guard the driver uses is `/app/jm_b858q3/route_nav/route_guard.py` (not /app/jm_sft); entrypoint_vf.py and geo_cands.py reach it via `route_nav`.
  Overwrite that file and delete `__pycache__/route_guard.cpython-312.pyc` beside it.
- v5e route_guard.py, sha256 81b6d9a726f67342b263e7043e581d25db6183adb096935f27186efc66a38b07:
  `<HOME>/remote441_guard/driver/hyb_g1s225_gon5e/route_nav/route_guard.py` (same path on this server and the remote).
- ENV (11): `JM_GUARD_TF=1 JM_GUARD_TF_ALAT=2 JM_GUARD_TF_RELEASE=ahead JM_GUARD_TF_DONE=5 JM_GUARD_TF_TMAX=14 JM_GUARD_TF_DMAX=4 JM_GUARD_TF_VMAX=16 JM_GUARD_TF_CLAMP=3 JM_GUARD_TF_CLAMP_S=4 JM_GUARD_TF_BEND=10 JM_GUARD_TF_COC=1`
- Dockerfile template: `<HOME>/remote441_guard/driver/hyb_g1s225_gon5e/Dockerfile` (change FROM to the VF image; it COPYs, deletes the pyc, sets ENV, RUN-asserts the CoC read from a real DriveResponse proto).
- No conflict with the VF: guard_preview only calls g.check / g.shift (v4 part, escalation restored); v5e equals v4 there (switch off: 0 of 117k calls differ). Turn-follow (TF) acts only on the plan after the VF pick.
- Exact replay (D256 style), `<HOME>/remote441_guard/guard_v5/v5e_replay.py` (original `<SFT_ROOT>/analysis/qsel/route_guard/v5/v5e_replay.py`):
  1. on the server that has rollout.asl (before deleting it): `python remote441_guard/guard_v4/pack_inputs.py --roots <run> [<run>_rerun] --out <packdir> --workers 8`
  2. the run's rollout_slim.npz must exist (CoC per call).
  3. `python -I v5e_replay.py --packs <packdir> --name <name> [--out <dir>]` -> scenes with a "v5e on" time differ; others are bit-identical; check no_coc == 0.
  4. rerun only the differing scenes with the VF+v5e image + a few unchanged controls (same_runs.py bit check); judge with VF roots + v5e partial roots (later root wins).
  The VF changes plans, so the scenes where v5e engages can differ from G1 225 gv4's (441: 4 = 27e14d22 3a48e906 a4d2f7cf b680a689, val182: 1 = c3d4065e; <SRV>-0c correction); replay is exact only to the first divergence -> step 4 is required.
