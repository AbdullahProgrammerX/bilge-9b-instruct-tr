"""Draw the banner of the model card (docs/assets/banner.png): name, one line about the model, a few labels.

The picture is generated, not taken from anywhere: a dark field with a small network of points on the right.
A fixed seed keeps it the same on every run.

  python scripts/make_banner.py [--out docs/assets/banner.png]
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
W, H, S = 1600, 520, 2  # drawn at twice the size, then reduced for smooth edges
FONTS = Path("C:/Windows/Fonts")
BG_TOP, BG_BOTTOM = (11, 17, 32), (17, 30, 54)
POINT, LINE, ACCENT = (125, 211, 252), (56, 120, 170), (94, 234, 212)
TEXT, MUTED = (241, 245, 249), (160, 174, 192)


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size * S)


def network(draw: ImageDraw.ImageDraw, glow: ImageDraw.ImageDraw) -> None:
    rng = random.Random(9)
    pts = []
    while len(pts) < 70:
        x, y = rng.uniform(0.52, 0.99) * W, rng.uniform(0.06, 0.94) * H
        if all(math.dist((x, y), p) > 38 for p in pts):
            pts.append((x, y))
    for i, a in enumerate(pts):
        near = sorted(pts[:i] + pts[i + 1:], key=lambda b: math.dist(a, b))[:3]
        for b in near:
            d = math.dist(a, b)
            if d < 150:
                fade = (a[0] - 0.5 * W) / (0.5 * W)
                col = tuple(int(c * (0.35 + 0.5 * fade)) for c in LINE)
                draw.line([(a[0] * S, a[1] * S), (b[0] * S, b[1] * S)], fill=col, width=2 * S // 2)
    for x, y in pts:
        r = rng.choice([2, 2, 3, 3, 4])
        bright = rng.random() < 0.12
        col = ACCENT if bright else POINT
        draw.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=col)
        if bright:
            g = r * 5
            glow.ellipse([(x - g) * S, (y - g) * S, (x + g) * S, (y + g) * S], fill=(*ACCENT, 90))


def chip(draw: ImageDraw.ImageDraw, x: int, y: int, label: str) -> int:
    f = font("seguisb.ttf", 19)
    w = draw.textlength(label, font=f) / S
    draw.rounded_rectangle([x * S, y * S, (x + w + 32) * S, (y + 38) * S], radius=19 * S,
                           outline=ACCENT, width=2 * S // 2 + 1, fill=(18, 38, 56))
    draw.text(((x + 16) * S, (y + 19) * S), label, font=f, fill=TEXT, anchor="lm")
    return int(x + w + 32 + 12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs/assets/banner.png")
    a = ap.parse_args()
    img = Image.new("RGB", (W * S, H * S))
    px = ImageDraw.Draw(img)
    for y in range(H * S):  # vertical gradient
        t = y / (H * S)
        px.line([(0, y), (W * S, y)], fill=tuple(int(BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * t) for i in range(3)))
    glow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    network(px, ImageDraw.Draw(glow_layer))
    img.paste(glow_layer.filter(ImageFilter.GaussianBlur(14 * S)), (0, 0), glow_layer.filter(ImageFilter.GaussianBlur(14 * S)))
    shade = Image.new("L", img.size, 0)  # darken behind the text so it stays readable
    sd = ImageDraw.Draw(shade)
    for x in range(int(0.62 * W * S)):
        sd.line([(x, 0), (x, H * S)], fill=int(170 * (1 - x / (0.62 * W * S)) ** 1.4))
    img.paste(Image.new("RGB", img.size, BG_TOP), (0, 0), shade)

    d = ImageDraw.Draw(img)
    d.text((72 * S, 150 * S), "Sezgi", font=font("segoeuib.ttf", 92), fill=TEXT, anchor="ls")
    d.text((72 * S, 214 * S), "Bilge-9B-Instruct-TR", font=font("segoeuisl.ttf", 44), fill=TEXT, anchor="ls")
    d.text((72 * S, 268 * S), "Türkçe sohbet ve araç çağırma modeli", font=font("segoeui.ttf", 27), fill=MUTED, anchor="ls")
    d.text((72 * S, 303 * S), "Turkish chat and tool-calling model", font=font("segoeui.ttf", 22), fill=MUTED, anchor="ls")
    x = 72
    for label in ("v0.3", "SFT + DPO", "Araç çağırma · Tool calling", "9B · bf16 · GGUF"):
        x = chip(d, x, 344, label)
    d.text((72 * S, 470 * S), "Built with Bilge  ·  Abdullah Doğan", font=font("segoeui.ttf", 18), fill=MUTED, anchor="ls")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    img.resize((W, H), Image.LANCZOS).save(a.out, optimize=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
