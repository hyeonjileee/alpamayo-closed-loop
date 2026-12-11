#!/usr/bin/env python3
"""Rebuild the report GIFs (3 demos + 1 failure) from the logged runs. CPU only: Pillow + numpy.

Input  _downloads/gif_inputs/<scene8>/  (GitHub Release asset gif_inputs.tar, fetched by scripts/reproduce.sh)
         frames/<frame_start_us>.jpg    V2's front camera (camera_front_wide_120fov, 1900x1080), re-rendered by the
                                        NuRec renderer from V2's own logged poses (one frame per 0.1 s)
         overlay.json.gz                per frame: the human (GT) path and the three policies' paths projected into
                                        that frame, the other policies' car positions; map inset geometry; failure
                                        type and time of each policy (src/vail_alpasim/eval/scoring_events.py)
         inset_bg.png                   map background of the inset (lane and road edges from the scene's HD map)
Output out/gifs/<scene8>_<name>.gif     960x540, 10 fps; plus PNG stills at the report's still times

The overlay was computed from the evaluation logs (V2 and Baseline: the scored rollouts; V1: a later rerun of the
same V1 image that kept the camera log, with the same failure type and time as the scored run).

    python3 scripts/make_gifs.py [--inputs DIR] [--out DIR] [--scene 637fd51a ...]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"637fd51a": "demo1_high_speed_curve", "09528162": "demo2_right_turn",
         "403d558a": "demo3_parked_cars", "c4a58f83": "failure_night_right_turn"}
FONTS = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]
GIF_W, GIF_H = 960, 540


def font(size: int) -> ImageFont.FreeTypeFont:
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def searchsorted(a: list[int], x: int) -> int:
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def draw_x(d, x, y, r, rgb, w):
    for sg in (-1, 1):
        d.line([(x - r, y - r * sg), (x + r, y + r * sg)], fill=(20, 20, 20), width=w + 4)
        d.line([(x - r, y - r * sg), (x + r, y + r * sg)], fill=rgb, width=w)


class Scene:
    def __init__(self, d: Path):
        with gzip.open(d / "overlay.json.gz", "rt") as fh:
            self.m = json.load(fh)
        self.dir = d
        self.bg = Image.open(d / "inset_bg.png").convert("RGB")
        W, H = self.m["frame_size"]
        self.S = int(H * 0.42)
        self.font, self.small, self.cap = font(max(18, H // 34)), font(max(16, H // 42)), font(max(28, H // 16))
        self.arms = self.m["arms"]
        for a in self.arms:
            a["rgb"] = tuple(a["rgb"])

    def inset(self, t: int) -> Image.Image:
        R, WIN, S = self.m["inset"]["R"], self.m["inset"]["WIN"], self.S
        k_scale = S / (2 * WIN * R)
        v2 = self.arms[0]
        kb = min(searchsorted(v2["ts"], t), len(v2["ts"]) - 1)
        cx, cy = v2["fpx"][kb]
        x0, y0 = cx - WIN * R, cy - WIN * R
        im = self.bg.crop((int(x0), int(y0), int(x0 + 2 * WIN * R), int(y0 + 2 * WIN * R))).resize((S, S))
        di = ImageDraw.Draw(im)
        lw = max(3, S // 110)

        def loc(qq):
            return [((u - x0) * k_scale, (v - y0) * k_scale) for u, v in qq]

        g = loc(self.m["inset"]["gt_fpx"])
        for i in range(0, len(g) - 1, 2):
            di.line([g[i], g[i + 1]], fill=(80, 80, 80), width=lw)
        for a in reversed(self.arms):
            k = min(searchsorted(a["ts"], t) + 1, a["iend"])
            qq = loc(a["fpx"][:max(k, 1)])
            if len(qq) >= 2:
                di.line(qq, fill=a["rgb"], width=lw + 1, joint="curve")
            x, y = qq[-1]
            if a["fail"] and t >= a["t_end"]:
                draw_x(di, x, y, lw * 3, a["rgb"], lw)
            else:
                di.ellipse([x - lw * 2, y - lw * 2, x + lw * 2, y + lw * 2], fill=a["rgb"], outline=(20, 20, 20), width=2)
        bar = 10
        bx, by = S - 20 - bar * R * k_scale, S - 18
        di.line([(bx, by), (bx + bar * R * k_scale, by)], fill=(0, 0, 0), width=4)
        di.text((bx, by - self.small.size - 10), f"{bar} m", fill=(0, 0, 0), font=self.small)
        di.rectangle([0, 0, S - 1, S - 1], outline=(30, 30, 30), width=3)
        return im

    def frame(self, fr: dict) -> Image.Image:
        t, m = fr["t"], self.m
        img = Image.open(self.dir / "frames" / f"{t}.jpg").convert("RGB")
        d = ImageDraw.Draw(img)
        w = max(4, img.size[0] // 220)
        pix = fr["gt"]
        for i in range(0, len(pix) - 1, 2):
            seg = [tuple(pix[i]), tuple(pix[i + 1])]
            d.line(seg, fill=(20, 20, 20), width=w + 4)
            d.line(seg, fill=(255, 255, 255), width=w)
        for a, pix in reversed(list(zip(self.arms, fr["arms"]))):
            if len(pix) >= 2:
                d.line([tuple(q) for q in pix], fill=(20, 20, 20), width=w + 4, joint="curve")
                d.line([tuple(q) for q in pix], fill=a["rgb"], width=w, joint="curve")
        for a, car in zip(self.arms[1:], fr["cars"]):
            if car["xy"] is None:
                continue
            x, y = car["xy"]
            if car["ended"]:
                draw_x(d, x, y, w * 3, a["rgb"], w)
            else:
                d.ellipse([x - w * 3, y - w * 3, x + w * 3, y + w * 3], fill=a["rgb"], outline=(20, 20, 20), width=3)
        t0 = m["t_scene0"]
        s = (t - t0) / 1e6
        head = f"{m['title']}  t = {s:4.1f} s"
        entries = [("Human (GT)", (255, 255, 255))]
        for a in (self.arms[2], self.arms[1], self.arms[0]):
            txt = a["label"]
            if a["fail"]:
                txt += f": {a['fail_label']} {(a['t_end'] - t0) / 1e6:.1f} s"
                if t > a["t_end"]:
                    txt += " (ended)"
            entries.append((txt, a["rgb"]))
        y0 = 12 + self.font.size + 10
        x, y, slots = 14, y0, []
        for txt, rgb in entries:
            wtxt = 46 + int(d.textlength(txt, font=self.small))
            if x > 14 and x + wtxt > img.size[0] - 14:
                x, y = 14, y + self.small.size + 10
            slots.append((x, y, txt, rgb))
            x += wtxt + 36
        d.rectangle([0, 0, img.size[0], y + self.small.size + 14], fill=(0, 0, 0))
        d.text((14, 12), head, fill=(255, 255, 255), font=self.font)
        for x, y, txt, rgb in slots:
            d.rectangle([x, y + 6, x + 36, y + 6 + w + 2], fill=rgb)
            d.text((x + 46, y - 2), txt, fill=(255, 255, 255), font=self.small)
        bar_bottom = y + self.small.size + 14
        img.paste(self.inset(t), (img.size[0] - self.S - 16, bar_bottom + 12))
        note = m["camera_note"]
        nw = d.textlength(note, font=self.small)
        d.rectangle([12, img.size[1] - self.small.size - 26, 28 + nw, img.size[1] - 10], fill=(0, 0, 0))
        d.text((20, img.size[1] - self.small.size - 22), note, fill=(255, 255, 255), font=self.small)
        cur = [c for (tc, c) in m["route_cmds"] if tc <= t]
        if m["route_label"] and cur:
            cap = f"{m['route_label']} : {cur[-1]}"
            tw = d.textlength(cap, font=self.cap)
            cx = min((img.size[0] - tw) / 2, img.size[0] - self.S - 16 - 24 - tw)
            cy, pad = bar_bottom + 22, 18
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(layer).rounded_rectangle(
                [cx - pad, cy - pad // 2, cx + tw + pad, cy + self.cap.size + pad], radius=14, fill=(0, 0, 0, 150))
            img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
            ImageDraw.Draw(img).text((cx, cy), cap, fill=(255, 255, 255), font=self.cap, stroke_width=3,
                                     stroke_fill=(0, 0, 0))
        return img


def quantize(img: Image.Image, fixed: list[tuple[int, int, int]]) -> Image.Image:
    """256-colour GIF frame. The overlay colours (`fixed`) keep their own palette slots; without them the small
    legend swatches and path lines take the nearest camera colour (orange turns brown, blue turns teal at night)."""
    n = 256 - len(fixed)
    pal = img.quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).getpalette()[:3 * n]
    ref = Image.new("P", (1, 1))
    ref.putpalette(pal + [c for rgb in fixed for c in rgb])
    return img.quantize(palette=ref, dither=Image.Dither.NONE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=ROOT / "_downloads/gif_inputs")
    ap.add_argument("--out", type=Path, default=ROOT / "out/gifs")
    ap.add_argument("--scene", action="append", default=[])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s8, name in NAMES.items():
        if a.scene and s8 not in a.scene:
            continue
        sc = Scene(a.inputs / s8)
        fixed = [(255, 255, 255), (0, 0, 0), (20, 20, 20)] + [arm["rgb"] for arm in sc.arms]
        frames = [quantize(sc.frame(fr).resize((GIF_W, GIF_H), Image.LANCZOS), fixed) for fr in sc.m["frames"]]
        gif = a.out / f"{s8}_{name}.gif"
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=False)
        t0 = sc.m["t_scene0"]
        for st in sc.m["stills_s"]:
            fr = min(sc.m["frames"], key=lambda f: abs((f["t"] - t0) / 1e6 - st))
            sc.frame(fr).save(a.out / f"{s8}_{name}_{st:04.1f}s.png")
        fails = ", ".join(f"{x['label']} {x['fail_label']} {(x['t_end'] - t0) / 1e6:.1f} s" if x["fail"]
                          else f"{x['label']} pass" for x in sc.arms)
        print(f"{gif.relative_to(ROOT) if gif.is_relative_to(ROOT) else gif}: {len(frames)} frames, "
              f"{gif.stat().st_size / 1e6:.1f} MB  ({fails})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
