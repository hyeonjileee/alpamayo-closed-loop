#!/usr/bin/env python3
"""Relative PCS on val182 for the value-function runs (judge_val182 prints nan because the published
references have no val182 rollouts). Same method as leaderboard_623.py's 182 block: evaluate.py (zoib) on the scenes valid in every
run, only our runs fitted, scale anchored on WK@final and P4b at their 441 PCS from the 441+182 board (read: "on the 441 scale if WK and
P4b keep their 441 PCS"). The board's 12 val182 runs + the VF runs below that exist. Writes <SFT_ROOT>/pipeline/judge/val182_relpcs.md.
    python -I rel_pcs182.py [--extra NAME=BASE ...]      (BASE relative to <SFT_ROOT>, its _rerun added when present)"""
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, "<HOME>/jm/SFT/sft")
import leaderboard_623 as LB  # noqa: E402
import pcs441 as pc  # noqa: E402

S = Path("<SFT_ROOT>")
EXTRA = {"vf0": ["cl_val182_vf0"], "vf0d25": ["remote_runs/vf0d25_val182"], "vfg1 (λ)": ["remote_runs/vfg1_val182"],
         "vfg1p (Pareto)": ["remote_runs/vfg1p_val182"], "w 0.25 fixed": ["remote_runs/w025_val182"], "w 0.5 fixed": ["remote_runs/w05_val182"],
         "no CFG (w 1)": ["remote_runs/ns10_val182"]}
OUT = S / "pipeline/judge/val182_relpcs"


def roots_of(bases):
    return [r for b in bases for r in (S / b, S / f"{b}_rerun") if r.exists()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--extra", nargs="*", default=[]); a = ap.parse_args()
    for e in a.extra:
        EXTRA[e.split("=", 1)[0]] = [e.split("=", 1)[1]]
    with open(S / "pipeline/leaderboard_623/441/result/capability_ranking.csv") as f:
        p441 = {r["subject_id"]: float(r["policy_capability_score"]) for r in csv.DictReader(f)}
    anchor = {a: p441[LB.jm.safe(a)] for a in LB.ANCHORS}
    roots = {n: LB.val_roots(b) for n, b in LB.VAL.items()}
    for n, b in EXTRA.items():
        rs = roots_of(b)
        if rs and any(rs[0].glob("c*/aggregate/results-summary.json")):
            roots[n] = rs
    tabs = {n: LB.table(r) for n, r in roots.items()}
    b, common = LB.block(tabs)
    rolls = {n: pc.rollouts_of(r) for n, r in roots.items()}
    p = LB.pcs(rolls, common, OUT, refs=False, anchor=anchor)
    pcs_of = {n: (p[n][0] if n in p else anchor[n]) for n in roots}
    rows = sorted(roots, key=lambda n: -pcs_of[n])
    L = [f"# val182 relative PCS ({len(common)} scenes valid in all {len(roots)} runs)", "",
         f"- evaluate.py (zoib) on our runs only; scale anchored on WK@final = {anchor['WK@final']:.0f} and P4b = {anchor['P4b']:.0f} (their 441 PCS on the "
         "441+182 board), as the board's 182 block. WK / P4b rows are fixed by construction. Not comparable with the PAI board.", "",
         "| run | PCS ± std (rank range) | mean score | passes | partial passes | fails | lateral | offroad | at-fault coll. | at-fault incidents | km / incident | front-collision end | rear-end end |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in rows:
        x = b.loc[n]
        ps = f"{anchor[n]:.0f} (anchor)" if n in anchor else f"{p[n][0]:.0f} ± {p[n][1]:.0f} ({p[n][2]:.0f}–{p[n][3]:.0f})"
        km = x.km / x.inc if x.inc else float("inf")
        L.append(f"| {n} | {ps} | {x['mean']:.4f} | {int(x['pass'])} | {int(x.partial)} | {int(x.fail)} | {int(x.left_corridor_laterally)} | {int(x.offroad)} | "
                 f"{int(x.collision_at_fault)} | {int(x.inc)} | {km:.2f} | {int(x.front)} | {int(x.rear)} |")
    md = S / "pipeline/judge/val182_relpcs.md"
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
