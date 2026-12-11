"""Does collecting with the route guard on ("harness-in-the-loop") shrink the tail of off-path states?
Same model (LON-D50 LoRA), same 370 gcol scenes: lond_d50 (guard off, old nav) vs gcol_v1 (guard v1 on, hybrid nav).
Per-tick |lateral_dist_to_gt_trajectory| over the scored window (eval_relevant, up to the first corridor exit /
offroad / collision), one rollout per scene (the longest; reruns included)."""
import glob, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

SC = set(open('<SFT_ROOT>/analysis/qsel/gdagger/gcol_370.txt').read().split())
NAMES = ['lateral_dist_to_gt_trajectory', 'eval_relevant', 'left_corridor_laterally', 'offroad',
         'collision_front', 'collision_lateral', 'collision_rear']

def load(f):
    d = pd.read_parquet(f, columns=['name', 'timestamps_us', 'values', 'clipgt_id', 'rollout_id'])
    d = d[d.clipgt_id.isin(SC) & d.name.isin(NAMES)]
    out = []
    for (s, r), g in d.groupby(['clipgt_id', 'rollout_id']):
        p = g.pivot_table(index='timestamps_us', columns='name', values='values', aggfunc='last').sort_index()
        if 'lateral_dist_to_gt_trajectory' not in p:
            continue
        ev = p.get('eval_relevant', pd.Series(1.0, index=p.index)).fillna(0) > 0.5
        stop = np.zeros(len(p), bool)
        for c in ['left_corridor_laterally', 'offroad', 'collision_front', 'collision_lateral', 'collision_rear']:
            if c in p:
                stop |= p[c].fillna(0).to_numpy() > 0.5
        first = np.argmax(stop) if stop.any() else len(p)
        kind = None
        if stop.any():
            row = p.iloc[first]
            kind = next(c for c in ['left_corridor_laterally', 'offroad', 'collision_front', 'collision_lateral', 'collision_rear']
                        if c in p and row.get(c, 0) > 0.5)
        lat = np.abs(p['lateral_dist_to_gt_trajectory'].ffill().fillna(0).to_numpy())
        m = ev.to_numpy().copy(); m[first + 1:] = False
        out.append((s, r, len(p), lat[m], kind))
    return out

def collect(pattern):
    files = sorted(glob.glob(pattern))
    with ProcessPoolExecutor(8) as ex:
        res = [x for part in ex.map(load, files) for x in part]
    best = {}
    for s, r, n, lat, kind in res:
        if s not in best or n > best[s][0]:
            best[s] = (n, lat, kind)
    return best

def summ(name, best, common):
    lats = [best[s][1] for s in common]
    allv = np.concatenate(lats)
    smax = np.array([l.max() if len(l) else 0 for l in lats])
    smean = np.array([l.mean() if len(l) else 0 for l in lats])
    f1 = np.array([(l > 1).mean() if len(l) else 0 for l in lats])
    kinds = pd.Series([best[s][2] for s in common]).value_counts(dropna=False).to_dict()
    print(f'{name}: scenes {len(common)}, ticks {len(allv)}')
    print('  per-tick |lat| mean %.3f  p90 %.2f  p95 %.2f  p99 %.2f  max %.2f' % (allv.mean(), *np.percentile(allv, [90, 95, 99]), allv.max()))
    print('  share of ticks > 0.5 / 1 / 2 / 3 m: %.2f %% / %.2f %% / %.2f %% / %.2f %%' % tuple(100 * (allv > t).mean() for t in [0.5, 1, 2, 3]))
    print('  scenes whose max |lat| > 1 / 2 / 3 m: %d / %d / %d' % tuple((smax > t).sum() for t in [1, 2, 3]))
    print('  ending events:', kinds)
    return smean, f1, smax

if __name__ == '__main__':
    off = collect('<SFT_ROOT>/lond_d50/b*/c*/aggregate/metrics_unprocessed.parquet')
    on = collect('<SFT_ROOT>/gcol_v1/gv1b*/c*/aggregate/metrics_unprocessed.parquet')
    common = sorted(set(off) & set(on))
    print('gcol scenes found: off', len(off), 'on', len(on), 'common', len(common))
    a = summ('guard OFF (lond_d50, old nav)', off, common)
    b = summ('guard ON  (gcol_v1, v1 guard, hybrid nav)', on, common)
    for lab, x, y in [('scene mean |lat| (m)', a[0], b[0]), ('scene share of ticks > 1 m', a[1], b[1]), ('scene max |lat| (m)', a[2], b[2])]:
        d = y - x
        print(f'paired ON-OFF {lab}: {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(len(d)):.4f} (OFF mean {x.mean():.4f})')
