#!/usr/bin/env python3
"""ResNet18 2 x 3 grid of the front_wide frame at each decision t0 (frames_dataset.py's 512 x 288 JPEGs, resized to 224 x 384 like the
rear encoder), CPU. -> front_<name>.npz (key, grid 3072, ok)."""
import sys, numpy as np, pandas as pd, torch, torchvision
from PIL import Image
D, OUT = sys.argv[1], sys.argv[2]
torch.set_num_threads(8)
FR = pd.read_parquet(f"{D}/frames.parquet"); DE = pd.read_parquet(f"{D}/decisions.parquet")
f = FR[FR.cam == "camera_front_wide_120fov"].set_index(["session", "t"]).file
m = torchvision.models.resnet18(); m.load_state_dict(torch.load("<SFT_ROOT>/analysis/qsel/gate/vf/ctx/resnet18-f37072fd.pth", map_location="cpu"))
net = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4).eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
keys, G, ok = [], np.zeros((len(DE), 3072), np.float16), np.zeros(len(DE), bool); batch, idx = [], []
def flush():
    with torch.inference_mode():
        x = torch.stack(batch); g = torch.nn.functional.adaptive_avg_pool2d(net((x - mean) / std), (2, 3)).flatten(1).numpy()
    for j, i in enumerate(idx): G[i], ok[i] = g[j], True
    batch.clear(); idx.clear()
for i, r in enumerate(DE.itertuples()):
    keys.append(r.key)
    if (r.session, int(r.t0)) not in f.index: continue
    im = Image.open(f"{D}/{f.loc[(r.session, int(r.t0))]}").convert("RGB")
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255.0
    batch.append(torch.nn.functional.interpolate(x, size=(224, 384), mode="bilinear", antialias=True, align_corners=False)[0]); idx.append(i)
    if len(batch) == 64: flush()
if batch: flush()
np.savez(OUT, key=np.array(keys), grid=G, ok=ok); print(f"wrote {OUT}: {ok.sum()} of {len(DE)} decisions")
