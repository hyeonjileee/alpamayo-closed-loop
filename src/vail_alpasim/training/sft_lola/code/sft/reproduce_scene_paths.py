#!/usr/bin/env python3
"""Per-scene data paths for the WK / P4b / R3 reproduce bundle (REPRODUCE_WK_P4B_R3.md section 5; 10-19).

Writes three CSVs into OUT (default <HOME>/reproduce_wk_p4b_r3/scenes):
  wk_sft_scenes.csv      1,810 scenes of manifest.parquet (train 1,628 / val182): GT-follow rollout, pack, CoC npz
  p4b_dagger_scenes.csv  1,240 scenes of mini_r0_v4 (P4b DAgger rows): pre-SFT closed-loop rollout, pack, CoC npz
  r3_scenes.csv          902 scenes of scenes/lond_902.txt (P4b collection): rollout, recovery / on-track rows, packs
Every file has the scene's NuRec usdz (symlink under the AlpaSim workspace) and where it resolves (<DATA_ROOT> 26.04,
<DATA_ROOT> 26.01). Reads only; nothing else is written.

    python -I sft/reproduce_scene_paths.py [OUT]
"""
import glob, json, os, sys, zlib
from pathlib import Path
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "<HOME>/reproduce_wk_p4b_r3/scenes")
SFT = Path("<HOME>/jm/SFT"); D = Path("<SFT_ROOT>")
sc = pd.read_csv(SFT / "scenes/scenes.csv")[["scene_id", "release", "uuid", "usdz"]]
sc["usdz_nurec_source"] = sc.usdz.map(os.path.realpath)
ex = lambda p: p if isinstance(p, str) and os.path.exists(p) else ""
INFO = ["release", "uuid", "usdz", "usdz_nurec_source"]


def wk():
    m = pd.read_parquet(D / "manifest.parquet", columns=["scene_id", "split", "pack"])
    g = m.groupby("scene_id").agg(split=("split", "first"), n_moments=("split", "size"), pack_dir=("pack", "first")).reset_index()
    g["split"] = g.split.map({"train": "train", "val": "val182"})
    def src(p):
        try:
            return json.load(open(f"{p}/meta.json")).get("source_asl", "")
        except Exception:
            return ""
    g["gtfollow_rollout_asl"] = g.pack_dir.map(src)
    g["coc_npz"] = g.scene_id.map(lambda s: ex(f"{D}/coc/{s}.npz"))
    g["share_pack_dir"] = g.scene_id.map(lambda s: ex(f"{D}/share/SFT/packs/{s}"))
    return g.merge(sc, on="scene_id", how="left")[["scene_id", "split", "n_moments", *INFO, "gtfollow_rollout_asl",
                                                    "pack_dir", "coc_npz", "share_pack_dir"]].sort_values(["split", "scene_id"])


def p4b():
    d = pd.read_parquet(D / "dagger/manifest/mini_r0_v4.parquet", columns=["scene_id", "session_uuid", "asl", "pack", "coc_file", "band"])
    bands = d.groupby("scene_id").band.apply(lambda b: " ".join(f"{k}:{v}" for k, v in sorted(b.value_counts().items())))
    p = d.groupby("scene_id").agg(n_rows=("band", "size"), session_uuid=("session_uuid", "first"),
                                  closedloop_rollout_asl=("asl", "first"), pack_dir=("pack", "first"),
                                  coc_npz=("coc_file", "first")).reset_index()
    p["rows_by_band"] = p.scene_id.map(bands)
    p["share_pack_dir"] = p.session_uuid.map(lambda u: ex(f"{D}/share/DAgger/packs/{u}"))
    return p.merge(sc, on="scene_id", how="left")[["scene_id", "n_rows", "rows_by_band", *INFO, "closedloop_rollout_asl",
                                                    "session_uuid", "pack_dir", "coc_npz", "share_pack_dir"]].sort_values("scene_id")


def r3():
    scenes = [l.strip() for l in open(SFT / "scenes/lond_902.txt") if l.strip()]
    st = pd.concat([pd.read_parquet(f, columns=["scene_id", "session_uuid", "asl"])
                    for f in sorted(glob.glob(f"{D}/dagger/lond/states/lond_b*.parquet"))]).drop_duplicates("scene_id").set_index("scene_id")
    r = pd.read_parquet(D / "dagger/manifest/r3_dag.parquet", columns=["scene_id", "src"])
    cnt = lambda df: df.scene_id.value_counts()
    rec, ont = cnt(r[r.src == "recovery"]), cnt(r[r.src == "ontrack"])
    vrc = cnt(pd.read_parquet(D / "dagger/manifest/r3_valrec.parquet", columns=["scene_id"]))
    voc = cnt(pd.read_parquet(D / "dagger/manifest/lonb_valdag.parquet", columns=["scene_id"]))
    status = {}                                        # scene -> statuses of every attempt (chunk-manifest.json)
    for cm in glob.glob(f"{D}/lond_p4b/b*/c*/chunk-manifest.json"):
        try:
            d = json.load(open(cm))
        except Exception:
            continue
        lists = [d] if isinstance(d, list) else [v for v in d.values() if isinstance(v, list)]
        for items in lists:
            for it in items:
                if isinstance(it, dict) and isinstance(it.get("clipgt_id"), str):
                    status.setdefault(it["clipgt_id"], []).append((it.get("status"), str(it.get("failure_reason") or "")))
    rows = []
    for s in scenes:
        u, a, note = st.session_uuid.get(s, ""), st.asl.get(s, ""), ""
        if not a:
            att = sorted(glob.glob(f"{D}/lond_p4b/b*/c*/rollouts/{s}/*/rollout.asl"))
            a = ";".join(att)
            sts = status.get(s, [])
            infra = sts and all(x[0] == "fail" and ("AioRpcError" in x[1] or "out of memory" in x[1]) for x in sts)
            note = ("every drive attempt hit an infrastructure error (connection timeout / out of GPU memory)" if infra
                    else "the drive passed but is not in the state table (lond_states)") + " -> no training rows"
        coc = glob.glob(f"{D}/dagger/coc/lond/b*/{u}.npz") if u else []
        rows.append(dict(scene_id=s, heldout_val=zlib.crc32(s.encode()) % 10 == 0,
                         n_recovery_train=int(rec.get(s, 0)), n_recovery_val=int(vrc.get(s, 0)),
                         n_ontrack_train=int(ont.get(s, 0)), n_ontrack_val=int(voc.get(s, 0)),
                         collection_rollout_asl=a, session_uuid=u,
                         recovery_pack_dir=ex(f"{D}/dagger/packs/r3/{u}") if u else "",
                         ontrack_pack_dir=ex(f"{D}/dagger/packs/lond/{u}") if u else "",
                         coc_npz=coc[0] if coc else "", note=note))
    out = pd.DataFrame(rows).merge(sc, on="scene_id", how="left")
    return out[["scene_id", "heldout_val", "n_recovery_train", "n_recovery_val", "n_ontrack_train", "n_ontrack_val", *INFO,
                "collection_rollout_asl", "session_uuid", "recovery_pack_dir", "ontrack_pack_dir", "coc_npz", "note"]].sort_values("scene_id")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("wk_sft_scenes.csv", wk), ("p4b_dagger_scenes.csv", p4b), ("r3_scenes.csv", r3)):
        df = fn(); df.to_csv(OUT / name, index=False); print(name, len(df))
