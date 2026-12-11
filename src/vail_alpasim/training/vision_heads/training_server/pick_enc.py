"""Pick the encoder for the b1 heads from the gcol runs (10-25, qsel; D355 + DINOv3 01:4x): mean of 4 out-of-fold AUCs at decision times,
0.4 s x 7 config - rear fast vs slow, rear approaching vs receding, front fast vs slow, front approaching vs receding. Candidates CNX
(torchvision ConvNeXt-T), DCNX (DINOv3 ConvNeXt-T), DVIT (DINOv3 ViT-S+/16); L3 (ResNet18 layer3) shown for reference only.
    python pick_enc.py DIR  -> prints the table, writes DIR/ENC_WINNER (convnext_t | dinov3_cnx_t | dinov3_vits16p)"""
import sys
D = sys.argv[1].rstrip("/") + "/"
ENC = {"CNX": "convnext_t", "DCNX": "dinov3_cnx_t", "DVIT": "dinov3_vits16p", "L3": "resnet18"}


def row(path):
    on, out = False, None
    for line in open(path):
        if line.startswith("decision times"): on = True
        if on and line.startswith("| 0.4x7 |"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]; out = (float(c[3]), float(c[4])); break
    return out


res = {}
for tag in ENC:
    try:
        r, f = row(D + f"RESULT_th3_gcol_rear_{tag}.md"), row(D + f"RESULT_th3_gcol_front_{tag}.md")
        res[tag] = (r[0], r[1], f[0], f[1], sum(r + f) / 4)
    except Exception as e:
        print(tag, "missing:", repr(e)[:80])
for t, v in res.items():
    print(f"{t:5s} rear fast/slow {v[0]:.3f} appr/rec {v[1]:.3f} | front fast/slow {v[2]:.3f} appr/rec {v[3]:.3f} | mean {v[4]:.3f}")
cand = {t: v for t, v in res.items() if t != "L3"}
if not cand: sys.exit("no candidate results")
w = max(cand, key=lambda t: (round(cand[t][4], 3), t == "CNX"))      # ties -> torchvision ConvNeXt-T (no extra licence)
open(D + "ENC_WINNER", "w").write(ENC[w] + "\n"); print("WINNER", w, ENC[w])
