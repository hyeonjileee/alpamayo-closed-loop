#!/usr/bin/env python3
"""Jev image labels for traffic-light state: the 90 frames Claude labelled by
eye in RED_LIGHT_PROXY.md (red_proxy_labels.parquet: t0 frames -> L0, t1 frames -> L1), each sent to Jev (POST /v1/systemone with image
assets, header TypeSafe-Danger-Zone-Images: true) as the front tele 30fov + front wide 120fov pair, one Choice question; the option order is
shuffled per call (Jev leans toward the first option). Output: jev_light_labels.parquet next to the Claude labels, agreement table.
    TYPESAFE_API_KEY=... python -I jev_light_label.py [--model jev-1.14.0] [--n 3]"""
import argparse, base64, json, os, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

LAB = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/red_proxy_labels.parquet"
OUT = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/jev_light_labels.parquet"
OPTS = {"R": "red: the traffic light that controls the ego vehicle's lane (straight ahead) shows red (a red arrow for our movement counts)",
        "G": "green: the traffic light that controls the ego vehicle's lane shows green",
        "Y": "yellow / amber: the controlling light shows yellow",
        "N": "no traffic light controls the ego lane here (only a stop sign, yield sign, crosswalk, or nothing)",
        "U": "unclear: a light is there but its colour for our lane cannot be read (too small, glare, occluded, conflicting heads)"}
Q = ("Two front camera images of the same moment from a car: 'tele' (narrow 30 degree view, zoomed) and 'wide' (120 degree view). "
     "What does the traffic light that applies to this car's lane show right now?")


def b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()


def ask(key, model, tele, wide, seed):
    keys = list(OPTS); random.Random(seed).shuffle(keys)
    body = {"model": model, "state": {"tele": "<<tele>>", "wide": "<<wide>>"},
            "questions": {"light": {"type": "choice", "instructions": Q, "criteria": {k: OPTS[k] for k in keys}}},
            "assets": {"<<tele>>": {"type": "image", "format": "jpg", "data_base64": b64(tele)},
                       "<<wide>>": {"type": "image", "format": "jpg", "data_base64": b64(wide)}}}
    req = urllib.request.Request("https://api.typesafe.ai/v1/systemone", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true"})
    for a in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:400]
            if e.code in (429, 500, 502, 503) and a < 3: time.sleep(2 ** a); continue
            return {"error": e.code, "msg": msg}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="jev-1.14.0"); ap.add_argument("--n", type=int, default=0); a = ap.parse_args()
    key = os.environ["TYPESAFE_API_KEY"]; L = pd.read_parquet(LAB)
    jobs = [(i, w, r[f"tele{w}"], r[f"wide{w}"], r[f"L{w}"]) for i, r in L.iterrows() for w in (0, 1)]
    if a.n: jobs = jobs[: a.n]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda j: ask(key, a.model, j[2], j[3], seed=j[0] * 2 + j[1]), jobs))
    if a.n:
        print(json.dumps(res[0], indent=1)[:2500]); return
    rows = []
    for (i, w, t, wd, lab), r in zip(jobs, res):
        ans = (r.get("answers") or {}).get("light") if "error" not in r else None
        rows.append(dict(sample=i, which=w, scene=L.scene[i], kind=L.kind[i], claude=lab, raw=json.dumps(r)[:2000],
                         jev=(ans or {}).get("choice"), conf=(ans or {}).get("confidence"), p_red=((ans or {}).get("probabilities") or {}).get("R"), model=a.model))
    D = pd.DataFrame(rows); D.to_parquet(OUT.replace(".parquet", f"_{a.model}.parquet"), index=False)
    print(pd.crosstab(D.claude, D.jev, margins=True).to_string())
    ok = D[D.claude.isin(["R", "G"]) & D.jev.notna()]
    print(f"agreement on all {len(D)}: {(D.claude == D.jev).mean():.2f}; on Claude R/G frames ({len(ok)}): {(ok.claude == ok.jev).mean():.2f}")


if __name__ == "__main__":
    sys.exit(main())
