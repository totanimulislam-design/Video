"""
Darunnazat Model School & College — Admission Campaign 2027
"Cinematic Archive" edition, rebuilt to the Voice of Dhaka design guide.

Design language
  deep blacks · warm monochrome archive · crimson & amber accents · 8mm gate rails
  CRT monitors · halftone prints on a cutting mat · projector grain · light leaks
  bilingual kinetic type (Hind Siliguri + tracked Montserrat / Bebas Neue)
  red-ink circles, highlighter sweeps, wax seals, chapter cards

Every photograph is the authentic institutional source; faces, uniforms and
hijabs are untouched. No facts (address, phone, awards) are invented.

    python scripts/render_film.py --preview 3,9,21,33,40,50,58
    python scripts/render_film.py --format master
    python scripts/render_film.py --format vertical
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import film_lib as F
from film_lib import (
    TYPE, paste, clamp01, smoothstep, ease_out, ease_in_out, lerp, window,
    BLACK, PAPER, GOLD, GOLD_BRIGHT, CRIMSON, IVORY, BONE, CHARCOAL,
    archival_bw, light_grade, tone_split, halation, ken_burns, crop_box_frac,
    red_circle, highlighter, seal, arrow_annot, make_vignette, make_dust_sprites,
    make_light_leak, paper_print, paper_texture, halftone, crt_monitor,
    add_soft_grain, soft_bloom, filmic_curve, gate_scrape, crop_map, to_sprite,
    print_point,
)

FPS = 25
DUR = 62.0
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMGDIR = os.path.join(ROOT, "images")
BUILD = os.environ.get("VIDEO_BUILD_DIR", "/tmp/video_build")

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------
class Layout:
    def __init__(self, vertical):
        self.V = vertical
        if not vertical:
            self.W, self.H = 1920, 1080
            self.mx = 120
            self.eye = 17
            self.mon = (84, 128, 1140, 690)
            self.info_x = 1340
            self.info_y = 190
            self.chap_num = 300
        else:
            self.W, self.H = 1080, 1920
            self.mx = 72
            self.eye = 20
            self.mon = (70, 300, 944, 560)
            self.info_x = 72
            self.info_y = 950
            self.chap_num = 380
        self.vig = make_vignette(self.W, self.H, 0.60 if vertical else 0.52)


def bottom_shade(w, h, top_frac=0.42, alpha=0.94, tint=(3, 4, 5)):
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 0:3] = tint
    ys = np.arange(h, dtype=np.float32) / h
    t = np.clip((ys - top_frac) / max(1e-4, 1 - top_frac), 0, 1) ** 1.35
    a[..., 3] = np.clip(t * alpha * 255, 0, 255)[:, None].astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def top_shade(w, h, alpha=0.8):
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 0:3] = (2, 3, 4)
    ys = np.arange(h, dtype=np.float32) / h
    t = np.clip(1.0 - ys / 0.30, 0, 1) ** 1.3
    a[..., 3] = np.clip(t * alpha * 255, 0, 255)[:, None].astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def paper_bg(w, h, seed=34):
    base = paper_texture(w, h, seed=seed, base=(206, 196, 174))
    a = np.asarray(base, np.float32) * 0.72
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    a *= np.clip(1.05 - r * 0.55, 0.18, 1.0)[..., None]
    # faint horizontal rules like a ledger
    lines = (np.sin(yy * math.pi / 46.0) * 0.5 + 0.5) ** 22
    a -= lines[..., None] * np.array((70, 62, 48), np.float32) * 0.10
    # red margin line
    mx = int(w * (0.058 if w > h else 0.09))
    a[:, mx:mx + 2] += np.array((60, 8, 10), np.float32)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


def cutting_mat(w, h, seed=8):
    base = np.array((33, 37, 32), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((h, w, 3), np.float32) + base
    for axis in (xx, yy):
        d = np.abs((axis % 48) - 24)
        out += (np.clip(1.0 - d / 1.1, 0, 1) * 0.08)[..., None] * np.array((64, 96, 80), np.float32)
        d2 = np.abs((axis % 240) - 120)
        out += (np.clip(1.0 - d2 / 1.3, 0, 1) * 0.22)[..., None] * np.array((92, 130, 112), np.float32)
    rng = np.random.default_rng(seed)
    out += (rng.standard_normal((h, w)).astype(np.float32) * 3.6)[..., None]
    # ruler strip along the left edge
    rx = 46
    strip = np.array((196, 186, 160), np.float32)
    out[:, :rx] = base * 0.4 + strip * 0.06
    for k in range(0, h, 12):
        L = rx * (0.55 if k % 60 else 0.9)
        out[k:k + 1, 4:int(L)] = strip * 0.35
    out[:, rx:rx + 1] = strip * 0.22
    # red measurement line and tape scraps
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    out *= np.clip(1.15 - r * 0.45, 0.25, 1.1)[..., None]
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")
    return img


# ---------------------------------------------------------------------------
# type composition helpers
# ---------------------------------------------------------------------------
def cap(txt, px, color=BONE, tracking=3.2, font="sans_semibold"):
    return TYPE.get(txt, font, px, color, tracking=tracking)


def headline(lines, px=60, font="bn_bold", gap=1.34, align="l"):
    """lines: [(text, color, glow|None), ...]"""
    sprites = []
    for text, color, glow in lines:
        sprites.append(TYPE.get(text, font, px, color, glow=glow, glow_r=16))
    g = int(px * (gap - 1.0))
    w = max(s.width for s in sprites)
    h = sum(s.height for s in sprites) + g * (len(sprites) - 1)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    y = 0
    for s in sprites:
        x = 0 if align == "l" else (w - s.width) // 2
        out.alpha_composite(s, (x, y))
        y += s.height + g
    return out


def one_line(parts, px=58, font="bn_bold", gap=18, glow=None):
    """parts: [(text, color, glow|None)] on a single baseline."""
    sprites = []
    for text, color, gl in parts:
        sprites.append(TYPE.get(text, font, px, color, glow=gl, glow_r=16))
    H = max(s.height for s in sprites)
    W = sum(s.width for s in sprites) + gap * (len(sprites) - 1)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    x = 0
    spans = []
    for s in sprites:
        out.alpha_composite(s, (x, H - s.height))
        spans.append((x, s.width))
        x += s.width + gap
    return out, spans


def rule(canvas, x, y, w, h=3, color=CRIMSON, alpha=1.0):
    if w <= 0 or alpha <= 0:
        return
    ImageDraw.Draw(canvas).rectangle([x, y, x + w, y + h], fill=(*color, int(255 * alpha)))


def hair(canvas, pts, color=GOLD, alpha=0.5, width=1):
    ImageDraw.Draw(canvas).line(pts, fill=(*color, int(255 * alpha)), width=width)


def corners(canvas, box, size=26, color=GOLD, alpha=0.5, w=1):
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(canvas)
    c = (*color, int(255 * alpha))
    for (x, y, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(x, y), (x + size * dx, y)], fill=c, width=w)
        d.line([(x, y), (x, y + size * dy)], fill=c, width=w)


def reveal(sprite, u, soft=70, direction="l", alpha=1.0):
    if sprite is None:
        return None
    if u <= 0.001:
        return None
    sp = F.wipe_reveal(sprite, ease_out(u, 2.3), direction, soft=soft)
    if sp is not None and alpha < 1.0:
        sp = F.scale_alpha(sp, alpha)
    return sp


def fade_up(canvas, sprite, x, y, u, dist=28, anchor="tl", alpha=1.0):
    if u <= 0:
        return
    sp = sprite
    e = ease_out(clamp01(u), 3.0)
    y2 = y + (1.0 - e) * dist
    a = clamp01(u / 0.5) * alpha
    paste(canvas, sp, x, y2, a, anchor)


def anim_rule(canvas, x, y, w_full, u, h=3, color=CRIMSON, alpha=1.0):
    if u <= 0 or w_full <= 0 or alpha <= 0:
        return
    w_now = int(round(w_full * ease_out(clamp01(u), 2.6)))
    if w_now > 0:
        ImageDraw.Draw(canvas).rectangle([x, y, x + w_now, y + h], fill=(*color, int(255 * alpha)))


def anim_headline(canvas, lines, x, y, t, t_in=0.0, px=60, font="bn_bold", gap=1.34,
                  align="l", stagger=0.14, dist=34, dur=0.55, alpha=1.0, anchor="tl"):
    """Animate each line of a headline with staggered slide-up + fade-in + subtle drift."""
    sprites = [TYPE.get(text, font, px, color, glow=glow, glow_r=16) for text, color, glow in lines]
    if not sprites:
        return 0, 0
    g = int(px * (gap - 1.0))
    w = max(s.width for s in sprites)
    h = sum(s.height for s in sprites) + g * (len(sprites) - 1)
    cy = y
    if anchor in ("mc", "bc", "tc"):
        cy = y - (h // 2 if anchor == "mc" else (h if anchor == "bc" else 0))
    for i, s in enumerate(sprites):
        u = clamp01((t - t_in - i * stagger) / dur)
        if u > 0:
            e = ease_out(u, 2.8)
            drift = -2.0 * clamp01((t - t_in - i * stagger) / 3.0)
            yy = cy + (1.0 - e) * dist + drift
            a = clamp01(u / 0.45) * alpha
            if align == "c":
                xx = x - s.width // 2 if anchor in ("mc", "tc", "bc") else x + (w - s.width) // 2
            else:
                xx = x
            paste(canvas, s, xx, yy, a, "tl")
        cy += s.height + g
    return w, h


def anim_one_line(canvas, parts, x, y, t, t_in=0.0, px=58, font="bn_bold", gap=18,
                  stagger=0.12, dist=26, dur=0.45, alpha=1.0, anchor="tl"):
    """Animate each part of a single-line phrase sequentially."""
    sprites = [TYPE.get(text, font, px, color, glow=gl, glow_r=16) for text, color, gl in parts]
    if not sprites:
        return 0, 0
    H = max(s.height for s in sprites)
    W = sum(s.width for s in sprites) + gap * (len(sprites) - 1)
    ox = x - (W // 2 if anchor in ("mc", "tc", "bc") else (W if anchor in ("tr", "br") else 0))
    oy = y - (H // 2 if anchor == "mc" else (H if anchor in ("bl", "br", "bc") else 0))
    cx = ox
    for i, s in enumerate(sprites):
        u = clamp01((t - t_in - i * stagger) / dur)
        if u > 0:
            e = ease_out(u, 2.8)
            yy = oy + (H - s.height) + (1.0 - e) * dist
            a = clamp01(u / 0.45) * alpha
            paste(canvas, s, cx, yy, a, "tl")
        cx += s.width + gap
    return W, H


# ---------------------------------------------------------------------------
# assets
# ---------------------------------------------------------------------------
class Assets:
    def __init__(self, lay):
        self.lay = lay
        self.dust = make_dust_sprites(seed=17, n=30)
        self.leak_warm = make_light_leak(lay.W, lay.H, seed=2, color=(255, 150, 74), strength=0.8)
        self.leak_red = make_light_leak(lay.W, lay.H, seed=7, color=(255, 74, 44), strength=0.9)
        self.paper = paper_bg(lay.W, lay.H).convert("RGBA")
        self.mat = cutting_mat(lay.W, lay.H).convert("RGBA")
        self.shade_b = bottom_shade(lay.W, lay.H, 0.50 if lay.V else 0.46, 0.96)
        self.shade_b2 = bottom_shade(lay.W, lay.H, 0.30, 0.85)
        self.shade_t = top_shade(lay.W, lay.H, 0.75)
        self.photos = self._grade()
        self.cards = self._cards()

    def _grade(self):
        out = {}
        src = {n: Image.open(os.path.join(IMGDIR, f"{n}.jpeg")).convert("RGB")
               for n in (1, 2, 3, 4, 7, 8, 10)}
        p = archival_bw(src[1], contrast=1.20, lift=1, hi=240,
                        tint=(214, 200, 176), shadow_tint=(9, 10, 12))
        out[1] = halation(p, amount=0.20, thresh=200, radius=12, color=(255, 186, 132))
        p = archival_bw(src[3], contrast=1.10, lift=2, hi=232,
                        tint=(204, 186, 156), shadow_tint=(11, 13, 14))
        out[3] = halation(p, amount=0.16, thresh=204, radius=10)
        p = light_grade(src[4], contrast=1.10, sat=0.70, warm=(1.05, 1.0, 0.93), black_pt=0.04)
        p = tone_split(p, shadow=(9, 14, 19), high=(255, 238, 210), amt=0.18)
        out[4] = halation(p, amount=0.18, thresh=206, radius=10)
        p = light_grade(src[2], contrast=1.08, sat=0.62, warm=(1.05, 1.0, 0.94), black_pt=0.035)
        p = tone_split(p, shadow=(10, 12, 15), high=(255, 234, 200), amt=0.20)
        out[2] = halation(p, amount=0.16, thresh=204, radius=10)
        p = light_grade(src[7], contrast=1.06, sat=0.64, warm=(1.05, 1.0, 0.94), black_pt=0.04)
        out[7] = halation(p, amount=0.15, thresh=204, radius=10)
        p = archival_bw(src[8], contrast=1.16, lift=3, hi=236,
                        tint=(212, 198, 172), shadow_tint=(10, 11, 13))
        out[8] = halation(p, amount=0.14, thresh=206, radius=8)
        p = light_grade(src[10], contrast=1.12, sat=0.55, warm=(1.04, 1.0, 0.95), black_pt=0.045)
        p = tone_split(p, shadow=(8, 10, 14), high=(248, 234, 210), amt=0.20)
        out[10] = halation(p, amount=0.22, thresh=206, radius=12)
        return out

    def _cards(self):
        V = self.lay.V
        if not V:
            w, h = 620, 420
        else:
            w, h = 640, 430
        m8 = crop_map(self.photos[8], 0.52, 0.62, 0.48, w, h)
        self.map_trophy = m8
        self.crop_trophy = (w, h, m8)
        self.card_trophy = paper_print(crop_box_frac(self.photos[8], 0.52, 0.62, 0.48, w, h),
                                       w, h, seed=13, rotate=-1.6, shadow=26,
                                       paper=(226, 216, 196))
        self.map_class = crop_map(self.photos[4], 0.44, 0.54, 0.80, w, h)
        self.crop_class = (w, h, self.map_class)
        self.card_class = paper_print(crop_box_frac(self.photos[4], 0.44, 0.54, 0.80, w, h),
                                      w, h, seed=23, rotate=-1.2, shadow=24,
                                      paper=(224, 214, 194))
        w7, h7 = (520, 390) if not V else (560, 420)
        self.map_craft = crop_map(self.photos[7], 0.46, 0.56, 0.515, w7, h7)
        self.crop_craft = (w7, h7, self.map_craft)
        self.card_craft = paper_print(crop_box_frac(self.photos[7], 0.46, 0.56, 0.515, w7, h7),
                                      w7, h7, seed=41, rotate=1.8, shadow=22,
                                      paper=(224, 214, 194))
        w8, h8 = (430, 350) if not V else (470, 380)
        c7b = crop_box_frac(self.photos[7], 0.72, 0.60, 0.40, w8, h8)
        self.card_craft2 = paper_print(c7b, w8, h8, seed=62, rotate=3.4, shadow=22,
                                       paper=(220, 210, 190))


# ---------------------------------------------------------------------------
# shared furniture
# ---------------------------------------------------------------------------
def rails(canvas, lay, alpha=1.0, top=True, bottom=True):
    d = ImageDraw.Draw(canvas)
    W, H = lay.W, lay.H
    rh = 26 if not lay.V else 34
    hw, step = (20, 46) if not lay.V else (18, 42)
    for y in ((0, H - rh) if (top and bottom) else ((0,) if top else (H - rh,))):
        d.rectangle([0, y, W, y + rh], fill=(10, 10, 11, int(210 * alpha)))
        for x in range(10, W - hw, step):
            d.rounded_rectangle([x, y + rh // 2 - 5, x + hw, y + rh // 2 + 5], radius=2,
                                fill=(222, 212, 192, int(140 * alpha)))


def header(canvas, lay, num, title, right, alpha=1.0, y=None):
    y = int(lay.mx * 0.62) if y is None else y
    x = lay.mx
    rule(canvas, x, y, 24, 3, CRIMSON, alpha)
    paste(canvas, cap(f"{num}  ·  {title}", lay.eye, GOLD_BRIGHT, 3.2), x + 36, y - 9, alpha)
    if right:
        paste(canvas, cap(right, int(lay.eye * 0.92), BONE, 2.4, "sans_medium"),
              lay.W - lay.mx, y - 8, alpha * 0.6, anchor="tr")


def lower_third(canvas, lay, sprites, y_bottom=None, x=None, rule_w=56, gap=16, alpha=1.0,
                anchor="bl", draw_rule=True, t=None, t_in=0.0, stagger=0.13, dur=0.50, dist=26):
    x = lay.mx if x is None else x
    y_bottom = (lay.H - 96 if not lay.V else lay.H - 150) if y_bottom is None else y_bottom
    total = sum(s.height for s in sprites) + gap * (len(sprites) - 1)
    y = y_bottom - total
    if draw_rule:
        if t is not None:
            anim_rule(canvas, x, y - 26, rule_w, (t - t_in) / 0.45, 3, CRIMSON, alpha)
        else:
            rule(canvas, x, y - 26, rule_w, 3, CRIMSON, alpha)
    cy = y
    for i, s in enumerate(sprites):
        if t is not None:
            u = clamp01((t - t_in - i * stagger) / dur)
            fade_up(canvas, s, x, cy, u, dist=dist, anchor=anchor if anchor != "bl" else "tl", alpha=alpha)
        else:
            paste(canvas, s, x, cy, alpha, anchor=anchor if anchor != "bl" else "tl")
        cy += s.height + gap
    return y



def place_center(canvas, sprite, cx, cy, alpha=1.0):
    paste(canvas, sprite, cx, cy, alpha, anchor="mc")


def src_point(crop, nx, ny):
    """Source-photo normalised point -> pixel inside the print's photo area."""
    w, h, (x0, y0, cw, ch, sw, sh) = crop
    return (nx * sw - x0) / cw * w, (ny * sh - y0) / ch * h


def tick_rail(canvas, t, x, y, w, labels, alpha=0.85, px=13, active=0.0):
    prog = ease_out(clamp01(t / 0.9), 2.0)
    d = ImageDraw.Draw(canvas)
    d.line([(x, y), (x + w * prog, y)], fill=(*GOLD, int(110 * alpha)), width=1)
    for frac, txt in labels:
        mx = x + w * frac
        if mx > x + w * prog:
            continue
        d.line([(mx, y - 5), (mx, y + 5)], fill=(*GOLD, int(200 * alpha)), width=1)
        paste(canvas, cap(txt, px, BONE, 2.2, "sans_medium"), mx, y + 12, alpha * 0.7, anchor="tc")
    if prog > active[0]:
        mx = x + w * active[0]
        d.line([(mx, y - 14), (mx, y + 14)], fill=(*CRIMSON, 230), width=2)


# ---------------------------------------------------------------------------
# chapter cards
# ---------------------------------------------------------------------------
def chapter_card(lay, t, dur, num_bn, num_en, title, kicker, seal_txt, sub=None):
    frame = Image.new("RGBA", (lay.W, lay.H), (5, 5, 6, 255))
    # fine paper grain, brighter than before so type reads
    rng = np.random.default_rng(int(t * 25) + 3)
    n = np.clip(0.5 + rng.standard_normal((lay.H // 3, lay.W // 3)).astype(np.float32) * 0.03, 0, 1)
    grain = Image.fromarray((n * 255).astype(np.uint8)).resize((lay.W, lay.H), Image.Resampling.BILINEAR)
    base = np.asarray(frame.convert("RGB"), np.float32) + (np.asarray(grain, np.float32)[..., None] - 128) * 0.35
    frame = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    frame.alpha_composite(lay.vig)
    cx = lay.W // 2
    # layout
    if not lay.V:
        y_top, y_bot = int(lay.H * 0.245), int(lay.H * 0.745)
        num_px = 300
    else:
        y_top, y_bot = int(lay.H * 0.30), int(lay.H * 0.66)
        num_px = 360
    k = ease_out(clamp01(t / 0.7), 2.4)
    hw = (lay.W * (0.34 if not lay.V else 0.42)) * k
    d = ImageDraw.Draw(frame)
    d.line([(cx - hw, y_top), (cx + hw, y_top)], fill=(*GOLD, 120), width=1)
    d.line([(cx - hw, y_bot), (cx + hw, y_bot)], fill=(*GOLD, 90), width=1)
    # kicker above rail
    paste(frame, cap(kicker, lay.eye, BONE, 4.2, "sans_semibold"), cx, y_top - 132,
          clamp01((t - 0.05) / 0.45) * 0.8, anchor="mc")
    # bengali chapter label
    paste(frame, TYPE.get(num_bn, "bn_semibold", int(lay.eye * 1.15), GOLD_BRIGHT, tracking=0.6),
          cx, y_top + 26, clamp01((t - 0.15) / 0.45) * 0.9, anchor="tc")
    # outline number between rails
    num = TYPE.get(num_en, "bebas", num_px, (10, 10, 11), tracking=8, stroke=2.2,
                   stroke_color=GOLD)
    a1 = clamp01((t - 0.15) / 0.55)
    if a1 > 0:
        sp = F.scale_alpha(num, a1) if a1 < 1 else num
        paste(frame, sp, cx, (y_top + y_bot) / 2 - num.height * 0.10, 1.0, anchor="mc")
    # title with a soft mask reveal, drawn above the number's baseline visually
    ttl = TYPE.get(title, "bebas", int(num_px * 0.255), IVORY, tracking=8)
    sp = reveal(ttl, (t - 0.35) / 0.75, soft=70)
    if sp is not None:
        paste(frame, sp, cx, y_bot + 24, 1.0, anchor="tc")
    if sub:
        paste(frame, TYPE.get(sub, "bn_medium", int(lay.eye * 1.3), BONE), cx,
              y_bot + 24 + ttl.height + 16, clamp01((t - 0.85) / 0.5) * 0.85, anchor="tc")
    if t > 0.8:
        s = Image.new("RGBA", (lay.W, lay.H), (0, 0, 0, 0))
        seal(s, seal_txt, cx, int(y_bot + (170 if not lay.V else 205)),
             int(52 if not lay.V else 58), alpha=0.7 * clamp01((t - 0.8) / 0.4))
        frame.alpha_composite(s)
    tail = clamp01((dur - t) / 0.28)
    head = smoothstep(t / 0.26)
    out = frame.convert("RGB")
    g = head * tail
    if g < 1.0:
        out = Image.blend(Image.new("RGB", out.size, BLACK), out, g)
    return out


def burn(frame, t, t0, dur=0.28, color=(255, 190, 126), amount=0.45):
    k = (t - t0) / dur
    if k < 0 or k > 1:
        return frame
    a = math.sin(math.pi * k) ** 1.5 * amount
    b = np.asarray(frame.convert("RGB"), np.float32) / 255.0
    c = np.array(color, np.float32) / 255.0
    out = 1.0 - (1.0 - b) * (1.0 - c[None, None, :] * a)
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# SCENE 01 — 0.0–7.0 · the dream (cold open)
# ---------------------------------------------------------------------------
def scene_01(t, lay, assets):
    p = assets.photos[1]
    frame = ken_burns(p, lay.W, lay.H, t, 6.6, 0.492, 0.565, 0.556, 0.495, 1.24, 1.02)
    frame = frame.convert("RGBA")
    la = window(t, 0.15, 4.2, 0.9, 1.4) * 0.42
    if la > 0:
        b = np.asarray(frame.convert("RGB"), np.float32) / 255.0
        lk = np.asarray(assets.leak_warm, np.float32) / 255.0 * la
        frame = Image.fromarray(np.clip((1 - (1 - b) * (1 - lk)) * 255, 0, 255).astype(np.uint8)).convert("RGBA")
    frame.alpha_composite(assets.shade_b)
    frame.alpha_composite(assets.shade_t)
    frame.alpha_composite(lay.vig)
    rails(frame, lay, 0.9)
    header(frame, lay, "01", "THE DREAM", "DARUNNAZAT ARCHIVE · NOV 2025",
           smoothstep((t - 0.55) / 0.7) * 0.85)
    tick_rail(frame, t, lay.W - lay.mx - 330, lay.H - 74, 330,
              [(0.16, "DREAM"), (0.5, "SCHOOL"), (0.84, "FUTURE")], 0.7,
              active=(min(1.0, t / 6.0),))
    if not lay.V:
        l1 = TYPE.get("প্রতিটি শিশুর হৃদয়ে লুকিয়ে থাকে", "bn_medium", 34, BONE, tracking=0.2)
        l2, spans = one_line([("একটি সুন্দর ভবিষ্যতের", IVORY, None),
                              ("স্বপ্ন", GOLD_BRIGHT, (255, 176, 88))], px=60)
        y2 = 884
        a1 = clamp01((t - 1.65) / 0.55)
        a2 = clamp01((t - 2.05) / 0.65)
        paste(frame, l1, lay.mx, y2 - l1.height - 4, a1 * 0.9)
        paste(frame, l2, lay.mx, y2, a2)
        wx = lay.mx + spans[1][0] + spans[1][1] / 2
        wy = y2 + l2.height * 0.60
        c = clamp01((t - 3.9) / 0.9)
        if c > 0:
            red_circle(frame, wx, wy, int(spans[1][1] * 0.70), int(60 * 0.9),
                       progress=ease_in_out(c), width=4, alpha=0.85, seed=14)
        # corner note
        paste(frame, cap("A FILM BY THE ARCHIVE — DHAKA", 11, BONE, 3.0, "sans_medium"),
              lay.W - lay.mx, lay.H - 96, 0.45, anchor="tr")
    else:
        l1 = TYPE.get("প্রতিটি শিশুর হৃদয়ে", "bn_medium", 46, BONE)
        l2 = TYPE.get("লুকিয়ে থাকে", "bn_medium", 46, BONE)
        l3, sp3 = one_line([("একটি সুন্দর", IVORY, None)], px=62)
        l4, spans = one_line([("ভবিষ্যতের", IVORY, None),
                              ("স্বপ্ন", GOLD_BRIGHT, (255, 176, 88))], px=62)
        y = lay.H - 560
        for i, (sp, a) in enumerate([(l1, clamp01((t - 1.55) / 0.5) * 0.85),
                                     (l2, clamp01((t - 1.75) / 0.5) * 0.85),
                                     (l3, clamp01((t - 2.0) / 0.55)),
                                     (l4, clamp01((t - 2.25) / 0.6))]):
            paste(frame, sp, lay.mx, y, a)
            y += sp.height + (12 if i < 1 else 4)
        wy = lay.H - 560 + (l1.height + 12) * 2 + l3.height + 4 + l4.height * 0.58
        c = clamp01((t - 3.9) / 0.9)
        if c > 0:
            red_circle(frame, lay.mx + spans[1][0] + spans[1][1] / 2, wy,
                       int(spans[1][1] * 0.72), int(58 * 0.95),
                       progress=ease_in_out(c), width=5, alpha=0.85, seed=14)
    g = smoothstep(t / 0.85) * (1 - smoothstep((t - 5.75) / 0.45))
    out = frame.convert("RGB")
    if g < 1:
        out = Image.blend(Image.new("RGB", out.size, BLACK), out, g)
    return out


# ---------------------------------------------------------------------------
# SCENE 02 — 7.0–16.0 · institution (CRT record)
# ---------------------------------------------------------------------------
def scene_02(t, lay, assets):
    tt = t
    dur = 8.0
    if tt < 0.18:
        rng = np.random.default_rng(int(tt * FPS) + 5)
        n = rng.integers(0, 255, (lay.H // 5, lay.W // 5), dtype=np.uint8)
        img = Image.fromarray(n).resize((lay.W, lay.H), Image.Resampling.NEAREST).convert("RGB")
        return Image.blend(Image.new("RGB", img.size, (12, 14, 13)), img, 0.5)
    frame = Image.new("RGBA", (lay.W, lay.H), (*BLACK, 255))
    # dark studio backdrop with a soft amber pool behind the monitor
    yy, xx = np.mgrid[0:lay.H, 0:lay.W].astype(np.float32)
    cx0, cy0 = lay.W * 0.40, lay.H * 0.44
    r = np.sqrt((xx - cx0) ** 2 + (yy - cy0) ** 2) / (lay.H * 0.75)
    glow = np.clip(1.0 - r, 0, 1) ** 2.4
    base = np.zeros((lay.H, lay.W, 3), np.float32) + np.array((8, 9, 10), np.float32)
    base += glow[..., None] * np.array((26, 20, 12), np.float32)
    frame = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    frame.alpha_composite(lay.vig)
    # CRT
    if not lay.V:
        sw = int(lay.mon[2] / 1.10)
        sh = int(sw * 10 / 16)
        scr = ken_burns(assets.photos[3], sw, sh, tt, dur, 0.50, 0.46, 0.52, 0.42, 1.05, 0.99)
    else:
        sw = int(lay.mon[2] / 1.045)
        sh = int(sw * 9 / 16)
        scr = ken_burns(assets.photos[3], sw, sh, tt, dur, 0.50, 0.44, 0.50, 0.41, 1.0, 0.95)
    mon = crt_monitor(scr, tt, label="CRT 04 · ARCHIVE 2025", glow_amt=0.5)
    mx = int(lay.mon[0] + (lay.mon[2] - mon.width) / 2)
    my = int(lay.mon[1] + (lay.mon[3] - mon.height) / 2 - 6 * math.sin(tt * 0.6))
    # cable
    d = ImageDraw.Draw(frame)
    d.line([(mx + mon.width // 2, my + mon.height - 4),
            (mx + mon.width // 2 + 48, my + mon.height + 60),
            (mx + mon.width // 2 + 10, lay.H)], fill=(17, 17, 19, 255), width=7)
    frame.alpha_composite(mon, (mx, my))
    # info
    x = lay.info_x
    y = lay.info_y
    a0 = clamp01(tt / 0.5)
    rule(frame, x, y, 30, 3, CRIMSON, a0)
    paste(frame, cap("ARCHIVE RECORD · DHAKA", lay.eye - 1, GOLD_BRIGHT, 3.0), x + 44, y - 10, a0 * 0.9)
    if not lay.V:
        n1 = TYPE.get("DARUNNAZAT", "bebas", 66, IVORY, tracking=4)
        n2 = TYPE.get("MODEL SCHOOL", "bebas", 66, IVORY, tracking=4)
        n3 = TYPE.get("AND COLLEGE", "bebas", 66, GOLD_BRIGHT, tracking=4)
        yy2 = y + 52
        for i, s in enumerate((n1, n2, n3)):
            a = clamp01((tt - 0.25 - i * 0.10) / 0.5)
            fade_up(frame, s, x, yy2, a, 18)
            yy2 += s.height + 4
        bn = TYPE.get("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 26, BONE)
        paste(frame, bn, x, yy2 + 10, clamp01((tt - 0.7) / 0.5) * 0.92)
        hair(frame, [(x, yy2 + 74), (x + 380, yy2 + 74)], GOLD, 0.35 * clamp01((tt - 0.8) / 0.5))
        mb = cap("ADMISSION CAMPAIGN 2027", 22, GOLD_BRIGHT, 3.4)
        paste(frame, mb, x, yy2 + 100, clamp01((tt - 0.9) / 0.5))
        q = TYPE.get("আধুনিক শিক্ষায় আলোকিত,", "bn_medium", 26, IVORY)
        q2 = TYPE.get("ইসলামী আদর্শে সমৃদ্ধ।", "bn_medium", 26, IVORY)
        paste(frame, q, x, yy2 + 146, clamp01((tt - 1.1) / 0.5) * 0.95)
        paste(frame, q2, x, yy2 + 146 + q.height + 6, clamp01((tt - 1.2) / 0.5) * 0.95)
        s = Image.new("RGBA", (lay.W, lay.H), (0, 0, 0, 0))
        seal(s, "EST. · 2025 ARCHIVE", x + 70, yy2 + 320, 54,
             alpha=0.62 * clamp01((tt - 1.4) / 0.5))
        frame.alpha_composite(s)
        # caption under the monitor
        paste(frame, cap("THE COURTYARD · STUDENTS GATHER BENEATH THE HOUSE MURAL", 12, BONE, 2.4, "sans_medium"),
              mx + 12, my + mon.height + 26, clamp01((tt - 0.6) / 0.5) * 0.55)
    else:
        n1 = TYPE.get("DARUNNAZAT", "bebas", 86, IVORY, tracking=3)
        n2 = TYPE.get("MODEL SCHOOL", "bebas", 86, IVORY, tracking=3)
        n3 = TYPE.get("AND COLLEGE", "bebas", 86, GOLD_BRIGHT, tracking=3)
        yy2 = y + 40
        for i, s in enumerate((n1, n2, n3)):
            fade_up(frame, s, x, yy2, clamp01((tt - 0.25 - i * 0.1) / 0.5), 20)
            yy2 += s.height + 2
        bn = TYPE.get("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 32, BONE)
        paste(frame, bn, x, yy2 + 14, clamp01((tt - 0.7) / 0.5) * 0.92)
        hair(frame, [(x, yy2 + 84), (x + 500, yy2 + 84)], GOLD, 0.35 * clamp01((tt - 0.8) / 0.5))
        paste(frame, cap("ADMISSION CAMPAIGN 2027", 26, GOLD_BRIGHT, 3.4), x, yy2 + 112,
              clamp01((tt - 0.9) / 0.5))
        q = TYPE.get("আধুনিক শিক্ষায় আলোকিত, ইসলামী আদর্শে সমৃদ্ধ।", "bn_medium", 30, IVORY)
        paste(frame, q, x, yy2 + 164, clamp01((tt - 1.1) / 0.5) * 0.95)
        s = Image.new("RGBA", (lay.W, lay.H), (0, 0, 0, 0))
        seal(s, "EST. · 2025 ARCHIVE", x + 70, yy2 + 300, 56, alpha=0.62 * clamp01((tt - 1.4) / 0.5))
        frame.alpha_composite(s)
        paste(frame, cap("THE COURTYARD · BENEATH THE HOUSE MURAL", 13, BONE, 2.2, "sans_medium"),
              mx + 8, my + mon.height + 22, 0.5)
    rails(frame, lay, 0.5, top=False)
    return frame.convert("RGB")


# ---------------------------------------------------------------------------
# SCENE 03 — 16.0–27.0 · modern education
# ---------------------------------------------------------------------------
def scene_03(t, lay, assets):
    tt = t
    if tt < 4.5:
        dur = 4.5
        if not lay.V:
            frame = ken_burns(assets.photos[4], lay.W, lay.H, tt, dur, 0.44, 0.44, 0.56, 0.50,
                              1.02, 1.16)
        else:
            frame = ken_burns(assets.photos[4], lay.W, lay.H, tt, dur, 0.62, 0.60, 0.66, 0.58,
                              1.02, 1.08, mode="height")
        frame = frame.convert("RGBA")
        # readability scrim only behind the lower third
        sc = bottom_shade(lay.W, lay.H, 0.58 if not lay.V else 0.52, 0.88)
        frame.alpha_composite(sc)
        frame.alpha_composite(assets.shade_t)
        header(frame, lay, "02", "THE CLASSROOM", "ARCHIVE · 2025", 0.85)
        eye = cap("MODERN QUALITY EDUCATION", lay.eye, GOLD_BRIGHT, 3.4)
        y = lay.H - (272 if not lay.V else 430)
        sp = reveal(eye, (tt - 0.30) / 0.5, 40)
        if sp is not None:
            frame.alpha_composite(sp, (lay.mx, y))
        head = headline([("শিক্ষা শুধু পাঠ্যবইয়ের", IVORY, None),
                         ("পাতায় সীমাবদ্ধ নয়", IVORY, None)],
                        px=58 if not lay.V else 56, gap=1.36)
        sp = reveal(head, (tt - 0.5) / 0.6, 80, "t")
        if sp is not None:
            frame.alpha_composite(sp, (lay.mx, y + 42))
        # red annotation over the window light, not faces
        if not lay.V:
            red_circle(frame, 1608, 448, 132, 86, progress=clamp01((tt - 1.7) / 0.8),
                       width=4, alpha=0.72, seed=4)
            paste(frame, cap("DAYLIGHT · IN SESSION", 12, CRIMSON, 2.4), 1462, 338,
                  clamp01((tt - 2.1) / 0.4) * 0.9, anchor="tl")
            arrow_annot(frame, 1462, 360, 1508, 402, clamp01((tt - 2.2) / 0.5), width=3)
        out = frame.convert("RGB")
        return burn(out, tt, dur - 0.30, 0.3)
    # ---- 3B: evidence board on the cutting mat ---------------------------
    tt2 = tt - 4.5
    frame = assets.mat.copy()
    frame.alpha_composite(lay.vig)
    header(frame, lay, "02", "THE EVIDENCE", "ARCHIVE FILE · 2025", 0.9)
    if not lay.V:
        # headline left
        hl = headline([("শিক্ষা এখানে", IVORY, None),
                       ("জীবন্ত এক অভিজ্ঞতা", GOLD_BRIGHT, (240, 168, 84))], px=52, gap=1.34)
        sp = reveal(hl, (tt2 - 0.05) / 0.7, 70, "t")
        if sp is not None:
            frame.alpha_composite(sp, (lay.mx, int(lay.H * 0.155)))
        # three words rail under the headline
        paste(frame, TYPE.get("জ্ঞান   ·   চিন্তাশক্তি   ·   সৃজনশীলতা", "bn_semibold", 30, BONE),
              lay.mx, int(lay.H * 0.155) + hl.height + 20, clamp01((tt2 - 0.5) / 0.5) * 0.85)
        # left print (classroom)
        c1 = assets.card_class
        c1x = int(lay.W * 0.285) - c1.width // 2
        c1y = int(lay.H * 0.585) - c1.height // 2
        a1 = clamp01(tt2 / 0.45)
        frame.alpha_composite(c1, (c1x, c1y + int((1 - a1) * 46)))
        sx, sy = src_point(assets.crop_class, 0.635, 0.640)
        bx, by = print_point(c1, c1x, c1y + int((1 - a1) * 46), sx, sy)
        red_circle(frame, bx, by, 130, 84, progress=clamp01((tt2 - 1.1) / 0.7), width=4,
                   alpha=0.8, seed=8)
        paste(frame, cap("CLASS IN SESSION · 2025", 12, CRIMSON, 2.6), int(lay.W * 0.10),
              int(lay.H * 0.855), clamp01((tt2 - 1.4) / 0.4) * 0.95)
        # right print (craft corner)
        c2 = assets.card_craft
        a2 = clamp01((tt2 - 0.22) / 0.45)
        c2x = int(lay.W * 0.655) - c2.width // 2
        c2y = int(lay.H * 0.43) + int((1 - a2) * 50) - c2.height // 2
        place_center(frame, c2, int(lay.W * 0.655), int(lay.H * 0.43) + int((1 - a2) * 50), a2)
        sx2, sy2 = src_point(assets.crop_craft, 0.497, 0.742)
        rx2, ry2 = print_point(c2, c2x, c2y, sx2, sy2)
        red_circle(frame, rx2, ry2, 58, 44, progress=clamp01((tt2 - 1.55) / 0.6), width=3,
                   alpha=0.82, seed=12)
        # caption tucked under the print, left-aligned with it
        paste(frame, cap("HANDMADE · FLOWERS & RAINBOW", 12, CRIMSON, 2.6), c2x + 8,
              c2y + c2.height + 18, clamp01((tt2 - 1.7) / 0.4) * 0.95)
        arrow_annot(frame, c2x + 30, c2y + c2.height + 10, rx2 - 26, ry2 + 40,
                    clamp01((tt2 - 1.8) / 0.5), width=3)
        # right column: metric blocks
        x = int(lay.W * 0.822)
        y = int(lay.H * 0.655)
        metrics = [("০১", "শ্রেণিকক্ষ", "CLASSROOMS"), ("০২", "শিক্ষার্থী", "STUDENTS"),
                   ("০৩", "শিক্ষক", "TEACHERS")]
        for i, (num, bn, en) in enumerate(metrics):
            a = clamp01((tt2 - 0.8 - i * 0.28) / 0.45)
            if a <= 0:
                continue
            paste(frame, TYPE.get(num, "bn_medium", 18, GOLD), x, y, a * 0.85)
            paste(frame, TYPE.get(bn, "bn_semibold", 30, IVORY), x + 34, y - 6, a)
            paste(frame, cap(en, 11, BONE, 2.4), x + 36, y + 30, a * 0.65)
            hair(frame, [(x, y + 52), (x + 150, y + 52)], GOLD, 0.25 * a)
            y += 74
    else:
        hl = headline([("শিক্ষা এখানে", IVORY, None),
                       ("জীবন্ত এক অভিজ্ঞতা", GOLD_BRIGHT, (240, 168, 84))], px=50, gap=1.32)
        sp = reveal(hl, (tt2 - 0.05) / 0.7, 70, "t")
        if sp is not None:
            frame.alpha_composite(sp, (lay.mx, int(lay.H * 0.115)))
        c1 = assets.card_class
        a1 = clamp01(tt2 / 0.45)
        c1cx, c1cy = lay.W // 2, int(lay.H * 0.455) + int((1 - a1) * 40)
        place_center(frame, c1, c1cx, c1cy, a1)
        sxv, syv = src_point(assets.crop_class, 0.635, 0.640)
        vx, vy = print_point(c1, c1cx - c1.width // 2, c1cy - c1.height // 2, sxv, syv)
        red_circle(frame, vx, vy, 96, 62, progress=clamp01((tt2 - 1.1) / 0.7), width=4,
                   alpha=0.8, seed=8)
        paste(frame, cap("CLASS IN SESSION", 12, CRIMSON, 2.6), lay.mx,
              int(lay.H * 0.585), clamp01((tt2 - 1.4) / 0.4) * 0.95)
        words = [("জ্ঞান", "KNOWLEDGE"), ("চিন্তাশক্তি", "IMAGINATION"),
                 ("সৃজনশীলতা", "CREATIVITY")]
        y = int(lay.H * 0.68)
        for i, (bn, en) in enumerate(words):
            a = clamp01((tt2 - 0.6 - i * 0.3) / 0.45)
            if a <= 0:
                continue
            sp = TYPE.get(bn, "bn_bold", 52, GOLD_BRIGHT if i == 2 else IVORY,
                          glow=(255, 172, 82) if i == 2 else None, glow_r=14)
            fade_up(frame, sp, lay.mx, y, a, 18)
            paste(frame, cap(en, 12, BONE, 2.6), lay.mx + 2, y + sp.height + 2, a * 0.7)
            y += sp.height + 54
    ph, spans = one_line([("আগামীর ", IVORY, None),
                          ("সম্ভাবনা", GOLD_BRIGHT, (255, 176, 88))], px=54 if not lay.V else 50)
    a = clamp01((tt2 - 2.9) / 0.6)
    if not lay.V:
        lx = lay.W // 2 + 120
        ly = lay.H - 96
        paste(frame, ph, lx, ly, a, anchor="bc")
        if a > 0.25:
            red_circle(frame, lx - ph.width // 2 + spans[1][0] + spans[1][1] / 2,
                       ly - ph.height * 0.52, int(spans[1][1] * 0.66),
                       int(ph.height * 0.62), progress=clamp01((tt2 - 3.1) / 0.7),
                       width=3, alpha=0.75, seed=31)
    else:
        paste(frame, ph, lay.W // 2, lay.H - 200, a, anchor="bc")
    return burn(frame.convert("RGB"), tt, 9.9, 0.25)


# ---------------------------------------------------------------------------
# SCENE 04 — 27.0–36.4 · values
# ---------------------------------------------------------------------------
def scene_04(t, lay, assets):
    tt = t
    if tt < 4.3:
        dur = 4.3
        if not lay.V:
            frame = ken_burns(assets.photos[2], lay.W, lay.H, tt, dur, 0.50, 0.40, 0.51, 0.45,
                              1.06, 1.14)
        else:
            frame = ken_burns(assets.photos[2], lay.W, lay.H, tt, dur, 0.50, 0.42, 0.50, 0.47,
                              1.02, 1.10, mode="height")
        frame = frame.convert("RGBA")
        frame.alpha_composite(assets.shade_b2)
        frame.alpha_composite(assets.shade_t)
        header(frame, lay, "03", "THE VALUES", "ADAB · CHARACTER · 2025", 0.85)
        eye = cap("ISLAMIC & MORAL VALUES", lay.eye, GOLD_BRIGHT, 3.6)
        y = lay.H - (300 if not lay.V else 470)
        sp = reveal(eye, (tt - 0.3) / 0.5, 40)
        if sp is not None:
            frame.alpha_composite(sp, (lay.mx, y))
        head = headline([("ইসলামী আদর্শ", GOLD_BRIGHT, (240, 168, 84)),
                         ("ও নৈতিক মূল্যবোধ", IVORY, None)],
                        px=60 if not lay.V else 58, gap=1.36)
        sp = reveal(head, (tt - 0.55) / 0.7, 80, "t")
        if sp is not None:
            frame.alpha_composite(sp, (lay.mx, y + 44))
        q = TYPE.get("আদব, নৈতিকতা ও মানবিকতার প্রত্যয়", "bn_medium", 27, BONE)
        paste(frame, q, lay.mx, y + 44 + head.height + 20, clamp01((tt - 1.2) / 0.5) * 0.85)
        return burn(frame.convert("RGB"), tt, dur - 0.3, 0.3)
    # ---- 4B: split plate, values list -----------------------------------
    tt2 = tt - 4.3
    if not lay.V:
        frame = ken_burns(assets.photos[2], lay.W, lay.H, tt2, 3.6, 0.50, 0.46, 0.52, 0.44,
                          1.26, 1.18)
    else:
        frame = ken_burns(assets.photos[2], lay.W, lay.H, tt2, 3.6, 0.50, 0.46, 0.50, 0.44,
                          1.24, 1.16, mode="height")
    frame = frame.convert("RGBA")
    d = ImageDraw.Draw(frame)
    if not lay.V:
        d.rectangle([lay.W * 0.58, -10, lay.W + 10, lay.H + 10], fill=(7, 8, 9, 244))
        hair(frame, [(lay.W * 0.58, 0), (lay.W * 0.58, lay.H)], GOLD, 0.22)
        x0 = int(lay.W * 0.625)
        y0 = int(lay.H * 0.30)
    else:
        d.rectangle([-10, lay.H * 0.425, lay.W + 10, lay.H + 10], fill=(6, 7, 8, 246))
        hair(frame, [(0, lay.H * 0.425), (lay.W, lay.H * 0.425)], GOLD, 0.25)
        x0 = lay.mx
        y0 = int(lay.H * 0.478)
    paste(frame, cap("THE VALUES WE TEACH", lay.eye, GOLD_BRIGHT, 3.2), x0, y0 - 44, 0.9)
    rule(frame, x0, y0 - 14, 26, 3, CRIMSON, 0.9)
    vals = [("নৈতিকতা", "MORALITY", "০১"), ("শিষ্টাচার", "ETIQUETTE", "০২"),
            ("মানবিকতা", "HUMANITY", "০৩")]
    y = y0 + 26
    for i, (bn, en, num) in enumerate(vals):
        a = clamp01((tt2 - 0.35 - i * 0.38) / 0.5)
        if a <= 0:
            continue
        px_v = 46 if not lay.V else 58
        sp = TYPE.get(bn, "bn_semibold", px_v, IVORY)
        gap_v = 62 if not lay.V else 54
        fade_up(frame, sp, x0 + 74, y, a, 16)
        paste(frame, cap(en, 12, BONE, 3.0), x0 + 76, y + sp.height + 4, a * 0.7)
        paste(frame, TYPE.get(num, "bn_medium", 20, GOLD), x0 + 16, y + 10, a * 0.8)
        hair(frame, [(x0 + 16, y + sp.height + 10), (x0 + 60, y + sp.height + 10)],
             CRIMSON, 0.7 * a, 2)
        y += sp.height + gap_v
    if lay.V:
        fy = int(lay.H * 0.895)
        hair(frame, [(lay.mx, fy), (lay.W - lay.mx, fy)], GOLD, 0.18 * clamp01((tt2 - 1.8) / 0.5))
        qb = TYPE.get("আদব · নৈতিকতা · মানবিকতা", "bn_medium", 24, BONE)
        qe = cap("CHARACTER BEFORE MARKS", 11, GOLD, 3.4)
        a = clamp01((tt2 - 1.9) / 0.5) * 0.85
        frame.alpha_composite(qb, (lay.mx, fy + 20))
        frame.alpha_composite(qe, (lay.mx, fy + 62))
    return frame.convert("RGB")


# ---------------------------------------------------------------------------
# SCENE 05 — 36.4–47.0 · achievement / creativity / joy
# ---------------------------------------------------------------------------
def scene_05(t, lay, assets):
    tt = t
    if tt < 3.6:
        # ---- 5A: trophy print pinned on a dark studio wall --------------
        frame = Image.new("RGBA", (lay.W, lay.H), (*BLACK, 255))
        bg = assets.photos[8].resize((lay.W, lay.H), Image.Resampling.BICUBIC)
        bg = bg.filter(ImageFilter.GaussianBlur(34))
        bg = Image.blend(bg, Image.new("RGB", bg.size, BLACK), 0.60)
        frame.alpha_composite(bg.convert("RGBA"))
        frame.alpha_composite(lay.vig)
        # faint archive grid
        d = ImageDraw.Draw(frame)
        for x in range(0, lay.W, 96):
            d.line([(x, 0), (x, lay.H)], fill=(*GOLD, 8))
        for y in range(0, lay.H, 96):
            d.line([(0, y), (lay.W, y)], fill=(*GOLD, 8))
        pr = assets.card_trophy
        if not lay.V:
            px_ = int(lay.W * 0.585) - pr.width // 2
            py_ = int(lay.H * 0.555) - pr.height // 2 + int(6 * math.sin(tt * 1.2))
            place_center(frame, pr, int(lay.W * 0.585), int(lay.H * 0.555) + int(6 * math.sin(tt * 1.2)))
            # archival photo corners, drawn on top of the print edge
            # archival photo corners
            cc = (206, 194, 170, 235)
            for (ox, oy, w_, h_) in ((8, 8, 46, 8), (8, 8, 8, 46),
                                     (pr.width - 54, 8, 46, 8), (pr.width - 16, 8, 8, 46),
                                     (8, pr.height - 16, 46, 8), (8, pr.height - 54, 8, 46),
                                     (pr.width - 54, pr.height - 16, 46, 8),
                                     (pr.width - 16, pr.height - 54, 8, 46)):
                ImageDraw.Draw(frame).rectangle([px_ + ox, py_ + oy, px_ + ox + w_ - 1,
                                                 py_ + oy + h_ - 1], fill=cc)

            sx, sy = src_point(assets.crop_trophy, 0.508, 0.632)
            bx, by = print_point(pr, px_, py_, sx, sy)
            red_circle(frame, bx, by, 44, 58, progress=clamp01((tt - 1.0) / 0.7), width=3,
                       alpha=0.92, seed=5)
            arrow_annot(frame, bx + 132, by - 176, bx + 52, by - 62,
                        clamp01((tt - 1.45) / 0.5), width=3)
            paste(frame, cap("THE AWARD · 2ND", 12, CRIMSON, 2.6),
                  bx + 140, by - 202, clamp01((tt - 1.55) / 0.4), anchor="tl")
            x = lay.mx
            paste(frame, cap("STUDENT ACHIEVEMENT", lay.eye, GOLD_BRIGHT, 3.2), x,
                  int(lay.H * 0.28), clamp01(tt / 0.5) * 0.9)
            head = headline([("প্রতিভার", IVORY, None),
                             ("স্বীকৃতি", GOLD_BRIGHT, (255, 172, 82))], px=66, gap=1.32)
            sp = reveal(head, (tt - 0.25) / 0.7, 70, "t")
            if sp is not None:
                frame.alpha_composite(sp, (x, int(lay.H * 0.28) + 44))
            paste(frame, TYPE.get("মেধা ও অধ্যবসায়ের স্বীকৃতি", "bn_medium", 28, BONE),
                  x, int(lay.H * 0.28) + 44 + head.height + 20,
                  clamp01((tt - 0.8) / 0.5) * 0.85)
            hair(frame, [(x, int(lay.H * 0.28) + 44 + head.height + 82),
                         (x + 250, int(lay.H * 0.28) + 44 + head.height + 82)],
                 GOLD, 0.3 * clamp01((tt - 0.9) / 0.5))
        else:
            px_ = lay.W // 2 - pr.width // 2
            py_ = int(lay.H * 0.28) - pr.height // 2
            place_center(frame, pr, lay.W // 2, int(lay.H * 0.34))
            sx, sy = src_point(assets.crop_trophy, 0.508, 0.632)
            bx, by = print_point(pr, px_, py_, sx, sy)
            red_circle(frame, bx, by, 50, 64, progress=clamp01((tt - 1.0) / 0.7), width=3,
                       alpha=0.92, seed=5)
            paste(frame, cap("THE AWARD · 2ND", 12, CRIMSON, 2.4),
                  bx + 60, by - 60, clamp01((tt - 1.4) / 0.4) * 0.95)
            paste(frame, cap("STUDENT ACHIEVEMENT", lay.eye, GOLD_BRIGHT, 2.8), lay.mx,
                  lay.H - 470, clamp01(tt / 0.5) * 0.9)
            head = headline([("প্রতিভার", IVORY, None),
                             ("স্বীকৃতি", GOLD_BRIGHT, (255, 172, 82))], px=62, gap=1.3)
            sp = reveal(head, (tt - 0.25) / 0.7, 70, "t")
            if sp is not None:
                frame.alpha_composite(sp, (lay.mx, lay.H - 420))
        return burn(frame.convert("RGB"), tt, 3.45, 0.25)
    if tt < 7.0:
        # ---- 5B: the handmade wall, two prints on the cutting mat --------
        tt2 = tt - 3.6
        frame = assets.mat.copy()
        frame.alpha_composite(lay.vig)
        header(frame, lay, "04", "THE PROOF", "CREATIVITY · 2025", 0.9)
        if not lay.V:
            c1 = assets.card_craft
            c1x = int(lay.W * 0.265) - c1.width // 2
            c1y = int(lay.H * 0.50) - c1.height // 2
            a1 = clamp01(tt2 / 0.45)
            frame.alpha_composite(c1, (c1x, c1y + int((1 - a1) * 40)))
            c2 = assets.card_craft2
            c2x = int(lay.W * 0.635) - c2.width // 2
            c2y = int(lay.H * 0.285) - c2.height // 2
            a2 = clamp01((tt2 - 0.2) / 0.45)
            frame.alpha_composite(c2, (c2x, c2y + int((1 - a2) * 46)))
            x = c1x + 6
            y = c1y + c1.height + 52
            head = headline([("হাতে-গড়া", IVORY, None),
                             ("আত্মবিশ্বাস", GOLD_BRIGHT, (240, 168, 84))], px=54, gap=1.30)
            sp = reveal(head, (tt2 - 0.15) / 0.7, 70, "t")
            if sp is not None:
                frame.alpha_composite(sp, (x, y))
            highlighter(frame, x, y + head.height - 38, head.width * 0.54, 12,
                        progress=clamp01((tt2 - 0.8) / 0.5), color=(222, 168, 64), alpha=0.24)
            paste(frame, cap("CREATIVITY & CONFIDENCE", lay.eye, GOLD_BRIGHT, 3.0), x,
                  y + head.height + 16, clamp01((tt2 - 0.5) / 0.5) * 0.9)
            # painted rainbow plaque held by the middle girl (photo px ~ 0.44/0.50 of crop)
            sx, sy = src_point(assets.crop_craft, 0.497, 0.742)
            bx, by = print_point(c1, c1x, c1y + int((1 - a1) * 40), sx, sy)
            red_circle(frame, bx, by, 62, 48, progress=clamp01((tt2 - 1.1) / 0.7), width=4,
                       alpha=0.9, seed=9)
            paste(frame, cap("HANDMADE · FLOWERS & RAINBOW", 11, CRIMSON, 2.4),
                  c1x + 6, c1y + c1.height + 14, clamp01((tt2 - 1.35) / 0.4) * 0.95)
        else:
            c1 = assets.card_craft
            c1x = lay.W // 2 - c1.width // 2
            c1y = int(lay.H * 0.28) - c1.height // 2
            frame.alpha_composite(c1, (c1x, c1y))
            head = headline([("হাতে-গড়া", IVORY, None),
                             ("আত্মবিশ্বাস", GOLD_BRIGHT, (240, 168, 84))], px=58, gap=1.28)
            sp = reveal(head, (tt2 - 0.15) / 0.7, 70, "t")
            if sp is not None:
                frame.alpha_composite(sp, (lay.mx, int(lay.H * 0.56)))
            highlighter(frame, lay.mx, int(lay.H * 0.56) + head.height - 40,
                        head.width * 0.58, 13, progress=clamp01((tt2 - 0.8) / 0.5),
                        color=(222, 168, 64), alpha=0.24)
            paste(frame, cap("CREATIVITY & CONFIDENCE", lay.eye, GOLD_BRIGHT, 2.8), lay.mx,
                  int(lay.H * 0.56) + head.height + 16, 0.9)
            sx, sy = src_point(assets.crop_craft, 0.497, 0.742)
            bx, by = print_point(c1, c1x, c1y, sx, sy)
            red_circle(frame, bx, by, 66, 52, progress=clamp01((tt2 - 1.1) / 0.7), width=4,
                       alpha=0.9, seed=9)
        return burn(frame.convert("RGB"), tt2, 3.25, 0.22)
    tt3 = tt - 7.0
    if not lay.V:
        frame = ken_burns(assets.photos[3], lay.W, lay.H, tt3, 3.6, 0.50, 0.64, 0.54, 0.46,
                          1.18, 1.06)
    else:
        frame = ken_burns(assets.photos[3], lay.W, lay.H, tt3, 3.6, 0.50, 0.62, 0.53, 0.44,
                          1.10, 1.0, mode="height")
    frame = frame.convert("RGBA")
    frame.alpha_composite(bottom_shade(lay.W, lay.H, 0.56 if not lay.V else 0.50, 0.9))
    frame.alpha_composite(assets.shade_t)
    header(frame, lay, "04", "THE PROOF", "PLAYGROUND · 2025", 0.8)
    eye = cap("JOYFUL LEARNING", lay.eye, GOLD_BRIGHT, 3.4)
    y = lay.H - (250 if not lay.V else 420)
    sp = reveal(eye, (tt3 - 0.25) / 0.5, 40)
    if sp is not None:
        frame.alpha_composite(sp, (lay.mx, y))
    head = TYPE.get("আনন্দময় শিক্ষাজীবন", "bn_bold", 60 if not lay.V else 58, IVORY,
                    glow=(255, 178, 96), glow_r=12)
    sp = reveal(head, (tt3 - 0.4) / 0.7, 90)
    if sp is not None:
        frame.alpha_composite(sp, (lay.mx, y + 40))
    if not lay.V and tt3 > 1.0:
        red_circle(frame, lay.mx + head.width * 0.64, y + 40 + head.height * 0.58,
                   int(head.width * 0.29), 52, progress=clamp01((tt3 - 1.0) / 0.7),
                   width=3, alpha=0.72, seed=22)
    return frame.convert("RGB")


# ---------------------------------------------------------------------------
# SCENE 06 — 47.0–62.0 · invitation + end card
# ---------------------------------------------------------------------------
def scene_06(t, lay, assets):
    if t < 4.9:
        panel_w = 0 if lay.V else int(lay.W * 0.475)
        if not lay.V:
            # photograph occupies the right side, clean panel on the left
            pic_w = lay.W - panel_w
            pic = ken_burns(assets.photos[10], pic_w, lay.H, t, 6.0, 0.46, 0.46, 0.47, 0.49,
                            1.10, 1.0, mode="width")
            frame = Image.new("RGBA", (lay.W, lay.H), (*BLACK, 255))
            frame.alpha_composite(pic.convert("RGBA"), (panel_w, 0))
            # panel
            panel = np.zeros((lay.H, panel_w, 3), np.float32) + np.array((9, 9, 10), np.float32)
            yy, xx = np.mgrid[0:lay.H, 0:panel_w].astype(np.float32)
            glow = np.clip(1.0 - np.sqrt((xx - panel_w * 0.2) ** 2 + (yy - lay.H * 0.3) ** 2)
                           / (lay.W * 0.55), 0, 1) ** 2.2
            panel += glow[..., None] * np.array((26, 19, 11), np.float32)
            frame.paste(Image.fromarray(np.clip(panel, 0, 255).astype(np.uint8), "RGB"), (0, 0))
            frame.alpha_composite(assets.shade_t.crop((0, 0, panel_w, lay.H)), (0, 0))
            # seam
            d = ImageDraw.Draw(frame)
            d.line([(panel_w, 0), (panel_w, lay.H)], fill=(*GOLD, 60))
            d.line([(panel_w + 6, 0), (panel_w + 6, lay.H)], fill=(*GOLD, 18))
            # right-side photo scrim (top + bottom) so the seam reads
            frame.alpha_composite(assets.shade_t.crop((0, 0, pic_w, lay.H)), (panel_w, 0))
            frame.alpha_composite(bottom_shade(pic_w, lay.H, 0.72, 0.9), (panel_w, 0))
            # photo caption

            # type column
            xL = lay.mx
            y0 = 286
            rule(frame, xL, y0, 48, 3, CRIMSON, clamp01(t / 0.4))
            paste(frame, cap("ADMISSION CAMPAIGN 2027", lay.eye, GOLD_BRIGHT, 3.6), xL + 24,
                  y0 - 9, clamp01(t / 0.4) * 0.85)
            a = clamp01((t - 0.25) / 0.5)
            paste(frame, cap("ADMISSION OPEN", 15, BONE, 4.6, "sans_semibold"), xL, y0 + 92, a * 0.8)
            bn_big = TYPE.get("ভর্তি চলছে", "bn_bold", 88, IVORY, glow=(255, 146, 92), glow_r=16)
            paste(frame, bn_big, xL, y0 + 120, clamp01((t - 0.3) / 0.6))
            yr = TYPE.get("২০২৭ শিক্ষাবর্ষ", "bn_semibold", 38, GOLD_BRIGHT, glow=(240, 168, 84),
                          glow_r=10)
            paste(frame, yr, xL, y0 + 120 + bn_big.height - 14, clamp01((t - 0.5) / 0.5))
            hair(frame, [(xL, y0 + 120 + bn_big.height + yr.height + 14),
                         (xL + 300, y0 + 120 + bn_big.height + yr.height + 14)],
                 GOLD, 0.35 * clamp01((t - 0.7) / 0.5))
            sub = headline([("আপনার সন্তানের সুন্দর আগামী", IVORY, None),
                            ("গড়ার যাত্রায় আমাদের", IVORY, None),
                            ("সঙ্গে থাকুন", GOLD_BRIGHT, None)],
                           px=27, font="bn_medium", gap=1.5)
            paste(frame, sub, xL, y0 + 120 + bn_big.height + yr.height + 44,
                  clamp01((t - 0.7) / 0.6) * 0.94)
            # index rows along the bottom of the panel
            rows = [("01", "ADMISSION OPEN", "ভর্তি চলছে"),
                    ("02", "ACADEMIC YEAR", "২০২৭ শিক্ষাবর্ষ"),
                    ("03", "GET IN TOUCH", "যোগাযোগ করুন")]
            ry = lay.H - 300
            for i, (num, en, bn) in enumerate(rows):
                a = clamp01((t - 1.15 - i * 0.16) / 0.4)
                if a <= 0:
                    continue
                hair(frame, [(xL, ry - 16), (xL + 380, ry - 16)], GOLD, 0.22 * a)
                paste(frame, cap(num, 11, GOLD, 2.2), xL, ry, a * 0.9)
                paste(frame, cap(en, 11, BONE, 2.6), xL + 40, ry, a * 0.7)
                paste(frame, TYPE.get(bn, "bn_medium", 20, IVORY), xL + 40, ry + 20, a * 0.85)
                ry += 74
        else:
            # vertical: photo top 62%, plate bottom
            pic_h = int(lay.H * 0.60)
            pic = ken_burns(assets.photos[10], lay.W, pic_h, t, 6.0, 0.47, 0.44, 0.48, 0.47,
                            1.06, 1.0, mode="width")
            frame = Image.new("RGBA", (lay.W, lay.H), (*BLACK, 255))
            frame.alpha_composite(pic.convert("RGBA"), (0, 0))
            frame.alpha_composite(bottom_shade(lay.W, lay.H, 0.42, 0.98))
            frame.alpha_composite(assets.shade_t)
            d = ImageDraw.Draw(frame)
            d.line([(lay.mx, pic_h - 1), (lay.W - lay.mx, pic_h - 1)], fill=(*GOLD, 90))
            y0 = pic_h + 82
            rule(frame, lay.mx, y0, 46, 3, CRIMSON, clamp01(t / 0.4))
            paste(frame, cap("ADMISSION CAMPAIGN 2027", lay.eye, GOLD_BRIGHT, 3.2), lay.mx + 22,
                  y0 - 10, clamp01(t / 0.4) * 0.85)
            bn_big = TYPE.get("ভর্তি চলছে", "bn_bold", 92, IVORY, glow=(255, 146, 92), glow_r=16)
            paste(frame, bn_big, lay.mx, y0 + 40, clamp01((t - 0.3) / 0.6))
            yr = TYPE.get("২০২৭ শিক্ষাবর্ষ", "bn_semibold", 42, GOLD_BRIGHT, glow=(240, 168, 84),
                          glow_r=10)
            paste(frame, yr, lay.mx, y0 + 40 + bn_big.height - 16, clamp01((t - 0.5) / 0.5))
            sub = headline([("আপনার সন্তানের সুন্দর আগামী", IVORY, None),
                            ("গড়ার যাত্রায় আমাদের সঙ্গে থাকুন", GOLD_BRIGHT, None)],
                           px=30, font="bn_medium", gap=1.5)
            sy = y0 + 40 + bn_big.height + yr.height + 24
            paste(frame, sub, lay.mx, sy, clamp01((t - 0.7) / 0.6) * 0.94)
            rows = [("01", "ADMISSION OPEN", "ভর্তি চলছে"),
                    ("02", "ACADEMIC YEAR", "২০২৭ শিক্ষাবর্ষ"),
                    ("03", "GET IN TOUCH", "যোগাযোগ করুন")]
            ry = sy + sub.height + 54
            for i, (num, en, bn) in enumerate(rows):
                a = clamp01((t - 1.3 - i * 0.18) / 0.4)
                if a <= 0:
                    continue
                hair(frame, [(lay.mx, ry - 18), (lay.W - lay.mx, ry - 18)], GOLD, 0.20 * a)
                paste(frame, cap(num, 11, GOLD, 2.2), lay.mx, ry, a * 0.9)
                paste(frame, cap(en, 11, BONE, 2.8), lay.mx + 44, ry, a * 0.65)
                paste(frame, TYPE.get(bn, "bn_medium", 22, IVORY), lay.mx + 44, ry + 22,
                      a * 0.85)
                ry += 84
        return frame.convert("RGB")
    # ---------------- end card ----------------
    tt = t - 4.9
    frame = Image.new("RGBA", (lay.W, lay.H), (5, 5, 6, 255))
    frame.alpha_composite(assets.paper.convert("RGBA"))
    ov = np.zeros((lay.H, lay.W, 4), np.uint8)
    ov[..., 0:3] = (5, 5, 6)
    ov[..., 3] = 236
    frame.alpha_composite(Image.fromarray(ov, "RGBA"))
    frame.alpha_composite(lay.vig)
    k = ease_out(clamp01(tt / 1.3), 2.0)
    m = 54 if not lay.V else 48
    x0, y0, x1, y1 = m, m, lay.W - m, lay.H - m
    d = ImageDraw.Draw(frame)
    c = (*GOLD, 145)
    d.line([(x0, y0), (x0 + (x1 - x0) * k, y0)], fill=c)
    d.line([(x1, y0), (x1, y0 + (y1 - y0) * k)], fill=c)
    d.line([(x1, y1), (x1 - (x1 - x0) * k, y1)], fill=c)
    d.line([(x0, y1), (x0, y1 - (y1 - y0) * k)], fill=c)
    corners(frame, (x0 + 10, y0 + 10, x1 - 10, y1 - 10), 34, GOLD, 0.45, 2)
    cx = lay.W // 2
    if not lay.V:
        y = 150
        paste(frame, cap("ADMISSION CAMPAIGN 2027", 20, GOLD_BRIGHT, 6.2), cx, y,
              clamp01((tt - 0.25) / 0.6) * 0.95, anchor="tc")
        y += 58
        yr_sp = TYPE.get("2027", "bebas", 296, (10, 10, 11), tracking=6, stroke=2.0,
                         stroke_color=(150, 116, 62))
        paste(frame, yr_sp, cx, y, clamp01((tt - 0.35) / 0.7), anchor="tc")
        y += yr_sp.height - 2
        line = one_line([("ভর্তি চলছে", IVORY, None),
                         ("২০২৭ শিক্ষাবর্ষ", GOLD_BRIGHT, (240, 168, 84))], px=42, gap=26)
        sp, spans = line
        paste(frame, sp, cx, y, clamp01((tt - 0.7) / 0.6), anchor="tc")
        rw = 120 * ease_out(clamp01((tt - 0.8) / 0.6), 2.0)
        d.line([(cx - sp.width / 2 - rw - 26, y + sp.height * 0.52),
                (cx - sp.width / 2 - 26, y + sp.height * 0.52)], fill=(*GOLD, 180), width=2)
        d.line([(cx + sp.width / 2 + 26, y + sp.height * 0.52),
                (cx + sp.width / 2 + rw + 26, y + sp.height * 0.52)], fill=(*GOLD, 180), width=2)
        y += sp.height + 24
        en = headline([("DARUNNAZAT MODEL SCHOOL", IVORY, None),
                       ("AND COLLEGE", IVORY, None)], px=38, font="bebas", gap=1.2, align="c")
        sp = reveal(en, (tt - 1.0) / 0.7, 80)
        if sp is not None:
            frame.alpha_composite(sp, (cx - en.width // 2, y))
        y += en.height + 12
        paste(frame, TYPE.get("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 29,
                              GOLD_BRIGHT), cx, y, clamp01((tt - 1.2) / 0.5), anchor="tc")
        y += 44
        tag = TYPE.get("“আধুনিক শিক্ষায় আলোকিত, ইসলামী আদর্শে সমৃদ্ধ।”", "bn_bold", 30,
                       GOLD_BRIGHT, glow=(230, 160, 80), glow_r=10)
        sp = reveal(tag, (tt - 1.55) / 0.8, 70)
        if sp is not None:
            frame.alpha_composite(sp, (cx - tag.width // 2, y))
        a_ct = clamp01((tt - 1.95) / 0.6)
        if a_ct > 0:
            fy = lay.H - 150
            d.line([(cx - 230, fy - 30), (cx + 230, fy - 30)], fill=(*GOLD, int(70 * a_ct)))
            paste(frame, cap("ADDRESS", 9, GOLD, 2.8), cx - 230, fy, a_ct * 0.55)
            paste(frame, cap("CONTACT", 9, GOLD, 2.8), cx + 230, fy, a_ct * 0.55, anchor="tr")
            paste(frame, TYPE.get("[প্রতিষ্ঠানের ঠিকানা] · [অফিশিয়াল মোবাইল নম্বর]", "bn_medium",
                                  24, BONE), cx, fy + 26, a_ct * 0.75, anchor="tc")
            paste(frame, cap("TO BE COMPLETED BEFORE BROADCAST", 9, BONE, 2.2, "sans_medium"),
                  cx, fy + 64, a_ct * 0.34, anchor="tc")
    else:
        y = 360
        paste(frame, cap("ADMISSION CAMPAIGN", 26, GOLD_BRIGHT, 5.4), cx, y,
              clamp01((tt - 0.25) / 0.6) * 0.95, anchor="tc")
        y += 84
        yr_sp = TYPE.get("2027", "bebas", 356, (10, 10, 11), tracking=4, stroke=2.0,
                         stroke_color=(150, 116, 62))
        paste(frame, yr_sp, cx, y, clamp01((tt - 0.35) / 0.7), anchor="tc")
        y += yr_sp.height - 8
        bn = headline([("ভর্তি চলছে", IVORY, None),
                       ("২০২৭ শিক্ষাবর্ষ", GOLD_BRIGHT, (240, 168, 84))], px=52,
                      gap=1.24, align="c")
        sp = reveal(bn, (tt - 0.7) / 0.7, 70)
        if sp is not None:
            frame.alpha_composite(sp, (cx - bn.width // 2, y))
        y += bn.height + 30
        d.line([(cx - 250 * k, y), (cx + 250 * k, y)], fill=(*GOLD, 150))
        y += 28
        en = headline([("DARUNNAZAT MODEL", IVORY, None),
                       ("SCHOOL AND COLLEGE", IVORY, None)], px=52, font="bebas", gap=1.12,
                      align="c")
        sp = reveal(en, (tt - 1.0) / 0.7, 80)
        if sp is not None:
            frame.alpha_composite(sp, (cx - en.width // 2, y))
        y += en.height + 12
        paste(frame, TYPE.get("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 30,
                              GOLD_BRIGHT), cx, y, clamp01((tt - 1.2) / 0.5), anchor="tc")
        y += 56
        tag_lines = headline([("“আধুনিক শিক্ষায় আলোকিত,", GOLD_BRIGHT, (230, 160, 80)),
                              ("ইসলামী আদর্শে সমৃদ্ধ।”", GOLD_BRIGHT, (230, 160, 80))],
                             px=32, gap=1.35, align="c")
        sp = reveal(tag_lines, (tt - 1.55) / 0.8, 70)
        if sp is not None:
            frame.alpha_composite(sp, (cx - tag_lines.width // 2, y))
        a_ct = clamp01((tt - 1.95) / 0.6)
        if a_ct > 0:
            fy = lay.H - 390
            d.line([(lay.mx, fy - 26), (lay.W - lay.mx, fy - 26)],
                   fill=(*GOLD, int(60 * a_ct)))
            paste(frame, cap("ADDRESS", 9, GOLD, 2.8), lay.mx, fy, a_ct * 0.55)
            paste(frame, cap("CONTACT", 9, GOLD, 2.8), lay.W - lay.mx, fy, a_ct * 0.55,
                  anchor="tr")
            paste(frame, TYPE.get("[প্রতিষ্ঠানের ঠিকানা]", "bn_medium", 26, BONE),
                  cx, fy + 30, a_ct * 0.75, anchor="tc")
            paste(frame, TYPE.get("[অফিশিয়াল মোবাইল নম্বর]", "bn_medium", 26, BONE),
                  cx, fy + 74, a_ct * 0.75, anchor="tc")
            paste(frame, cap("TO BE COMPLETED BEFORE BROADCAST", 9, BONE, 2.2, "sans_medium"),
                  cx, fy + 128, a_ct * 0.34, anchor="tc")
    # slow breathing push — keeps the end card alive
    z = 1.0 + 0.022 * ease_in_out(clamp01(tt / 9.0))
    if z > 1.0005:
        nw, nh = int(lay.W * z), int(lay.H * z)
        big = frame.resize((nw, nh), Image.Resampling.BICUBIC)
        ox, oy = (nw - lay.W) // 2, (nh - lay.H) // 2
        frame = big.crop((ox, oy, ox + lay.W, oy + lay.H))
    g_out = 1.0 - smoothstep((t - 13.4) / 1.6)
    out = frame.convert("RGB")
    if g_out < 1:
        out = Image.blend(Image.new("RGB", out.size, BLACK), out, g_out)
    return out


# ---------------------------------------------------------------------------
# post & assembly
# ---------------------------------------------------------------------------
def post(img, t, lay, assets, idx):
    out = img.convert("RGB")
    out = filmic_curve(out, gamma=1.02)
    out = soft_bloom(out, 0.76, 0.12, 20)
    out = add_soft_grain(out, idx, amount=0.095)
    out = gate_scrape(out, idx)
    # dust: a couple of specks
    if idx % 2 == 0:
        spr = assets.dust
        rng = np.random.default_rng(idx * 17 + 5)
        layer = out.convert("RGBA")
        for _ in range(int(rng.integers(0, 3))):
            sp = spr[int(rng.integers(0, len(spr)))]
            layer.alpha_composite(sp, (int(rng.uniform(0, lay.W - sp.width)),
                                       int(rng.uniform(0, lay.H - sp.height))))
        out = layer.convert("RGB")
    return out


SCENES = [(0.0, 6.2, scene_01), (7.3, 15.3, scene_02), (16.1, 26.5, scene_03),
          (27.2, 36.0, scene_04), (36.7, 46.1, scene_05), (47.0, 62.0, scene_06)]

# chapter stabs sit exactly in the narration gaps
STABS = [
    (6.2, 7.3, "01", "THE INSTITUTION", "প্রতিষ্ঠান", "ADMISSION CAMPAIGN 2027"),
    (15.3, 16.1, "02", "THE CLASSROOM", "শ্রেণিকক্ষ", "MODERN QUALITY EDUCATION"),
    (26.5, 27.2, "03", "THE VALUES", "মূল্যবোধ", "ISLAMIC & MORAL EDUCATION"),
    (36.0, 36.7, "04", "THE PROOF", "প্রমাণ", "STUDENT DEVELOPMENT"),
    (46.1, 47.0, "05", "THE INVITATION", "আমন্ত্রণ", "ADMISSION 2027"),
]


def chapter_stab(lay, t, dur, num, title, bn, kicker):
    k = clamp01(t / dur)
    frame = Image.new("RGBA", (lay.W, lay.H), (*BLACK, 255))
    # faint gold hairline that wipes through
    d = ImageDraw.Draw(frame)
    cy = int(lay.H * 0.5)
    cx = lay.W // 2
    w = int(lay.W * 0.22 * ease_out(min(1.0, t / 0.35), 2.0))
    d.line([(cx - w, cy), (cx + w, cy)], fill=(*GOLD, 70), width=1)
    # number
    num_sp = TYPE.get(num, "bebas", 150 if not lay.V else 190, (9, 9, 10), tracking=6,
                      stroke=1.8, stroke_color=GOLD)
    a = clamp01(t / 0.18)
    paste(frame, F.scale_alpha(num_sp, a) if a < 1 else num_sp, cx, cy - 12, 1.0, anchor="mc")
    # title
    ttl = TYPE.get(title, "bebas", 52 if not lay.V else 60, IVORY, tracking=8)
    sp = reveal(ttl, (t - 0.06) / 0.3, soft=50)
    if sp is not None:
        paste(frame, sp, cx, cy + 96, 1.0, anchor="tc")
    bn_sp = TYPE.get(bn, "bn_semibold", 26 if not lay.V else 30, GOLD_BRIGHT)
    paste(frame, bn_sp, cx, cy + 96 + ttl.height + 12, clamp01((t - 0.12) / 0.3) * 0.9,
          anchor="tc")
    kk = cap(kicker, 11 if not lay.V else 13, BONE, 3.4, "sans_medium")
    paste(frame, kk, cx, cy - 130, clamp01((t - 0.05) / 0.25) * 0.6, anchor="tc")
    out = frame.convert("RGB")
    g = smoothstep(min(1.0, t / 0.12)) * (1.0 - smoothstep((t - (dur - 0.10)) / 0.10))
    if g < 1:
        out = Image.blend(Image.new("RGB", out.size, BLACK), out, g)
    return out


def build_frame(t, lay, assets):
    frame = None
    for t0, t1, num, title, bn, kicker in STABS:
        if t0 <= t < t1:
            frame = chapter_stab(lay, t - t0, t1 - t0, num, title, bn, kicker)
            break
    if frame is None:
        for t0, t1, fn in SCENES:
            if t0 <= t < t1:
                frame = fn(t - t0, lay, assets)
                break
    if frame is None:
        frame = Image.new("RGB", (lay.W, lay.H), BLACK)
    frame = post(frame, t, lay, assets, int(round(t * FPS)))
    # global gate weave (sub-pixel-ish)
    rng = np.random.default_rng(int(round(t * FPS)) * 3 + 1)
    dx = int(round(rng.normal(0, 0.55)))
    dy = int(round(rng.normal(0, 0.75)))
    if dx or dy:
        frame = frame.transform(frame.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy),
                                resample=Image.Resampling.BILINEAR)
    return frame


def render(fmt, previews=None, workers=2):
    vertical = fmt == "vertical"
    lay = Layout(vertical)
    assets = Assets(lay)
    outdir = os.path.join(BUILD, fmt)
    os.makedirs(outdir, exist_ok=True)
    if previews:
        for t in previews:
            im = build_frame(t, lay, assets)
            p = os.path.join(outdir, f"preview_{t:05.2f}.jpg")
            im.save(p, quality=93)
            print("preview", p)
        return outdir
    n = int(round(DUR * FPS))
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init, initargs=(lay, assets, outdir)) as pool:
            for i in pool.imap_unordered(_work, range(n), chunksize=2):
                if i % 125 == 0:
                    print(f"  {fmt}: {i}/{n}", flush=True)
    else:
        for i in range(n):
            build_frame(i / FPS, lay, assets).save(os.path.join(outdir, f"f_{i:05d}.png"))
            if i % 125 == 0:
                print(f"  {fmt}: {i}/{n}", flush=True)
    print("frames done:", outdir)
    return outdir


_WL = _WA = None
_WOUT = ""


def _init(lay, assets, outdir):
    global _WL, _WA, _WOUT
    _WL, _WA, _WOUT = lay, assets, outdir


def _work(i):
    # write inside the worker: keeps large frames out of the IPC pipe (low-RAM box)
    im = build_frame(i / FPS, _WL, _WA)
    im.save(os.path.join(_WOUT, f"f_{i:05d}.png"))
    return i


def encode(outdir, stem):
    wav = os.path.join(BUILD, "mix", "master_mix.wav")
    if not os.path.exists(wav):
        wav = os.path.join(ROOT, "voiceover-bengali.wav")
    out = os.path.join(ROOT, f"{stem}.mp4")
    cmd = [FFMPEG, "-y", "-framerate", str(FPS), "-i", os.path.join(outdir, "f_%05d.png"),
           "-i", wav, "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-tune", "film",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", out]
    print("encoding:", out)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="master", choices=["master", "vertical", "both"])
    ap.add_argument("--preview", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-encode", action="store_true")
    args = ap.parse_args()
    previews = [float(x) for x in args.preview.split(",") if x.strip()]
    for fmt in (["master", "vertical"] if args.format == "both" else [args.format]):
        outdir = render(fmt, previews, args.workers)
        if not previews and not args.no_encode:
            stem = ("admission-campaign-2027-master" if fmt == "master"
                    else "admission-campaign-2027-vertical")
            encode(outdir, stem)


if __name__ == "__main__":
    main()
