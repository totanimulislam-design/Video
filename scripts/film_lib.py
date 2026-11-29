"""
Voice of Dhaka — cinematic design language library.

Shared rendering primitives for the Darunnazat admission film:
  * HarfBuzz + FreeType type renderer (Bengali conjuncts + tracked Latin caps)
  * archival grade (desaturated, crushed blacks, halation, sepia / monochrome)
  * analog textures (film grain, dust, scratches, gate weave, light leaks)
  * mixed-media framing (8mm film strip, CRT monitor, paper print, halftone)
  * annotation overlays (red-ink circles, highlighter sweeps, wax seals)

Everything here is deterministic: same time -> same pixels.
"""
import os
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import uharfbuzz as hb
import freetype

FPS = 25
W16, H16 = 1920, 1080
W9, H9 = 1080, 1920

# ----------------------------------------------------------------------------
# palette
# ----------------------------------------------------------------------------
INK = (8, 9, 11)
BLACK = (4, 4, 5)
CHARCOAL = (16, 17, 20)
PAPER = (226, 218, 200)
PAPER_WARM = (214, 201, 175)
SEPIA = (188, 155, 108)
GOLD = (212, 168, 92)
GOLD_BRIGHT = (240, 205, 138)
CRIMSON = (198, 33, 42)
CRIMSON_DEEP = (140, 20, 30)
IVORY = (238, 231, 216)
BONE = (206, 196, 178)
CRT_GREEN = (188, 226, 196)

FONT = {
    "bn_regular": "HindSiliguri-Regular.ttf",
    "bn_medium": "HindSiliguri-Medium.ttf",
    "bn_semibold": "HindSiliguri-SemiBold.ttf",
    "bn_bold": "HindSiliguri-Bold.ttf",
    "sans_medium": "Montserrat-Medium.ttf",
    "sans_semibold": "Montserrat-SemiBold.ttf",
    "sans_bold": "Montserrat-Bold.ttf",
    "sans_black": "Montserrat-ExtraBold.ttf",
    "bebas": "BebasNeue-Regular.ttf",
    "serif_bold": "PlayfairDisplay-Bold.ttf",
    "serif_italic": "PlayfairDisplay-Italic.ttf",
}


def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def smoothstep(u):
    u = clamp01(u)
    return u * u * (3.0 - 2.0 * u)


def ease_out(u, p=3.0):
    return 1.0 - (1.0 - clamp01(u)) ** p


def ease_in_out(u):
    u = clamp01(u)
    return 0.5 - 0.5 * math.cos(math.pi * u)


def lerp(a, b, u):
    return a + (b - a) * u


def window(t, t0, t1, fin=0.5, fout=0.5, ease=True):
    """Alpha envelope for overlays living inside [t0, t1]."""
    if t < t0 or t > t1:
        return 0.0
    a = clamp01((t - t0) / max(fin, 1e-6))
    b = clamp01((t1 - t) / max(fout, 1e-6))
    a = ease_out(a) if ease else a
    b = ease_out(b) if ease else b
    return min(a, b)


# ----------------------------------------------------------------------------
# typography
# ----------------------------------------------------------------------------
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts")


class Fonts:
    _inst = None

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self):
        self.hb = {}
        self.ft = {}
        self.upem = {}
        for key, fname in FONT.items():
            path = os.path.join(_FONT_DIR, fname)
            with open(path, "rb") as f:
                data = f.read()
            face = hb.Face(hb.Blob(data))
            font = hb.Font(face)
            self.hb[key] = (font, face.upem)
            self.ft[key] = freetype.Face(path)

    def render(self, text, font_key, px, color=IVORY, tracking=0.0, glow=None,
               glow_r=10, shadow=0.0, ss=2, stroke=0.0, stroke_color=None,
               grad=None, alpha_gain=1.0):
        """Rasterise one text line, returns tight RGBA sprite."""
        hb_font, upem = self.hb[font_key]
        ft_face = self.ft[font_key]
        big = max(4, int(round(px * ss)))
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)
        scale = big / float(upem)
        ft_face.set_pixel_sizes(0, big)
        pen_x = 0.0
        glyphs = []
        trk = tracking * ss
        infos, poss = buf.glyph_infos, buf.glyph_positions
        for i, (info, pos) in enumerate(zip(infos, poss)):
            gid = info.codepoint
            x = pen_x + pos.x_offset * scale
            y = -pos.y_offset * scale
            ft_face.load_glyph(gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
            slot = ft_face.glyph
            bmp = slot.bitmap
            arr = None
            if bmp.rows and bmp.width:
                arr = np.array(bmp.buffer, dtype=np.uint8).reshape((bmp.rows, bmp.width))
            glyphs.append([x + slot.bitmap_left, y - slot.bitmap_top, arr])
            pen_x += pos.x_advance * scale + (trk if i < len(infos) - 1 else 0.0)
        valid = [g for g in glyphs if g[2] is not None]
        if not valid:
            return Image.new("RGBA", (4, 4), (0, 0, 0, 0))
        pad = int(round((glow_r * 3 + (px * 0.35) + 6) * ss)) if glow else int(round(px * 0.35 * ss))
        min_x = min(g[0] for g in valid) - pad
        min_y = min(g[1] for g in valid) - pad
        max_x = max(g[0] + g[2].shape[1] for g in valid) + pad
        max_y = max(g[1] + g[2].shape[0] for g in valid) + pad
        w, h = int(math.ceil(max_x - min_x)), int(math.ceil(max_y - min_y))
        alpha = np.zeros((h, w), dtype=np.float32)
        for gx, gy, arr in valid:
            ox = int(round(gx - min_x))
            oy = int(round(gy - min_y))
            gh, gw = arr.shape
            src = arr.astype(np.float32) / 255.0
            dst = alpha[oy:oy + gh, ox:ox + gw]
            alpha[oy:oy + gh, ox:ox + gw] = src + dst * (1.0 - src)
        alpha = np.clip(alpha * alpha_gain, 0.0, 1.0)

        rgb = np.zeros((h, w, 3), dtype=np.float32)
        if grad is not None:
            top, bottom = np.array(grad[0], np.float32), np.array(grad[1], np.float32)
            u = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
            rgb[:] = top[None, None, :] * (1 - u) + bottom[None, None, :] * u
        else:
            rgb[:] = np.array(color, np.float32)[None, None, :]

        sprite = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        if glow is not None:
            a8 = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8))
            ga = a8.filter(ImageFilter.GaussianBlur(max(1.0, glow_r * ss / 2.0)))
            gcol = np.zeros((h, w, 4), dtype=np.uint8)
            gcol[..., 0], gcol[..., 1], gcol[..., 2] = glow
            gcol[..., 3] = np.clip(np.asarray(ga, np.float32) * 0.95, 0, 255).astype(np.uint8)
            sprite.alpha_composite(Image.fromarray(gcol, "RGBA"))
        if shadow > 0:
            a8 = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8))
            sa = a8.filter(ImageFilter.GaussianBlur(max(1.0, px * 0.09 * ss)))
            sc = np.zeros((h, w, 4), dtype=np.uint8)
            sc[..., 0], sc[..., 1], sc[..., 2] = 0, 0, 0
            sc[..., 3] = np.clip(np.asarray(sa, np.float32) * shadow, 0, 255).astype(np.uint8)
            sprite.alpha_composite(Image.fromarray(sc, "RGBA"), (0, int(px * 0.06 * ss)))
        fg = np.zeros((h, w, 4), dtype=np.uint8)
        fg[..., 0] = np.clip(rgb[..., 0], 0, 255).astype(np.uint8)
        fg[..., 1] = np.clip(rgb[..., 1], 0, 255).astype(np.uint8)
        fg[..., 2] = np.clip(rgb[..., 2], 0, 255).astype(np.uint8)
        fg[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        sprite.alpha_composite(Image.fromarray(fg, "RGBA"))
        if stroke > 0 and stroke_color is not None:
            a8 = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8))
            k = max(1, int(round(stroke * ss)))
            fat = a8.filter(ImageFilter.MaxFilter(2 * k + 1))
            sc = np.zeros((h, w, 4), dtype=np.uint8)
            sc[..., 0], sc[..., 1], sc[..., 2] = stroke_color
            sc[..., 3] = fat
            layer = Image.fromarray(sc, "RGBA")
            layer.alpha_composite(sprite)
            sprite = layer
        bbox = sprite.getbbox()
        if bbox:
            sprite = sprite.crop(bbox)
        return sprite.resize((max(1, sprite.width // ss), max(1, sprite.height // ss)),
                             Image.Resampling.LANCZOS)


class TypeCache:
    """Caches rendered sprites so the per-frame loop stays cheap."""

    def __init__(self):
        self.cache = {}

    def get(self, text, font, px, color=IVORY, tracking=0.0, glow=None, glow_r=10,
            shadow=0.0, grad=None, stroke=0.0, stroke_color=None):
        key = (text, font, px, tuple(color), round(tracking, 3), tuple(glow) if glow else None,
               glow_r, shadow, tuple(grad) if grad else None, stroke,
               tuple(stroke_color) if stroke_color else None)
        s = self.cache.get(key)
        if s is None:
            s = Fonts.get().render(text, font, px, color=color, tracking=tracking, glow=glow,
                                   glow_r=glow_r, shadow=shadow, grad=grad, stroke=stroke,
                                   stroke_color=stroke_color)
            self.cache[key] = s
        return s


TYPE = TypeCache()


# ----------------------------------------------------------------------------
# compositing helpers
# ----------------------------------------------------------------------------
def paste(base, sprite, x, y, alpha=1.0, anchor="tl"):
    """Paste RGBA sprite onto RGB/RGBA base with alpha scaling."""
    if alpha <= 0.004 or sprite is None:
        return
    x, y = int(round(x)), int(round(y))
    if anchor == "tc":
        x -= sprite.width // 2
    elif anchor == "tr":
        x -= sprite.width
    elif anchor == "ml":
        y -= sprite.height // 2
    elif anchor == "mc":
        x -= sprite.width // 2
        y -= sprite.height // 2
    elif anchor == "mr":
        x -= sprite.width
        y -= sprite.height // 2
    elif anchor == "bc":
        x -= sprite.width // 2
        y -= sprite.height
    elif anchor == "br":
        x -= sprite.width
        y -= sprite.height
    elif anchor == "bl":
        y -= sprite.height
    if alpha < 0.996:
        sprite = scale_alpha(sprite, alpha)
    if base.mode == "RGBA":
        base.alpha_composite(sprite, (x, y))
    else:
        base.paste(sprite, (x, y), sprite)


def scale_alpha(sprite, a):
    s = sprite.copy()
    alpha = s.getchannel("A")
    s.putalpha(alpha.point(lambda v: int(v * a)))
    return s


def screen(base, layer, alpha=1.0):
    """Screen-blend an RGB layer into a uint8 RGB image (in place)."""
    b = np.asarray(base, dtype=np.float32)
    l = np.asarray(layer.convert("RGB"), dtype=np.float32)
    if alpha < 1.0:
        l = (l * alpha).astype(np.float32)
    out = 255.0 - (255.0 - b) * (255.0 - l) / 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def multiply(base, layer, alpha=1.0):
    b = np.asarray(base, dtype=np.float32)
    l = np.asarray(layer.convert("RGB"), dtype=np.float32) / 255.0
    if alpha < 1.0:
        l = 1.0 - (1.0 - l) * alpha
    return Image.fromarray(np.clip(b * l, 0, 255).astype(np.uint8), "RGB")


# ----------------------------------------------------------------------------
# image grading
# ----------------------------------------------------------------------------
def _pil_from_float(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def desaturate(im, amount=0.7, warm=(1.04, 0.99, 0.92)):
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    l = a @ np.array([0.299, 0.587, 0.114], np.float32)
    out = a * (1.0 - amount) + l[..., None] * amount
    out *= np.array(warm, np.float32)[None, None, :]
    return _pil_from_float(out)


def archival_bw(im, contrast=1.18, lift=6, hi=232, tint=(201, 178, 140), shadow_tint=(14, 16, 20)):
    """High-contrast warm monochrome, like a printed archive still."""
    g = im.convert("L")
    a = np.asarray(g, dtype=np.float32) / 255.0
    a = (a - 0.5) * contrast + 0.5
    a = np.clip(a, 0.0, 1.0) ** 1.03
    tint = np.array(tint, np.float32)
    shadow = np.array(shadow_tint, np.float32)
    out = shadow[None, None, :] + a[..., None] * (tint - shadow)[None, None, :]
    out = out + lift
    return _pil_from_float(out)


def duotone(im, dark=(20, 18, 16), light=(226, 210, 178), contrast=1.1):
    g = np.asarray(im.convert("L"), np.float32) / 255.0
    g = np.clip((g - 0.5) * contrast + 0.5, 0, 1)
    d = np.array(dark, np.float32)
    l = np.array(light, np.float32)
    out = d[None, None, :] + g[..., None] * (l - d)[None, None, :]
    return _pil_from_float(out)


def crush_blacks(im, pt=0.06, gamma=1.0):
    a = np.asarray(im.convert("RGB"), np.float32) / 255.0
    a = np.clip((a - pt) / (1.0 - pt), 0, 1) ** gamma
    return _pil_from_float(a * 255.0)


def halation(im, amount=0.35, thresh=196, radius=16, color=(255, 176, 116)):
    """Warm bloom bleeding off highlights — cheap film halation."""
    small = im.convert("RGB").resize((im.width // 4, im.height // 4), Image.Resampling.BILINEAR)
    g = np.asarray(small.convert("L"), np.float32)
    m = np.clip((g - thresh) / (255.0 - thresh), 0.0, 1.0) ** 1.4
    glow = Image.fromarray((m * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(max(2, radius // 4)))
    glow = glow.resize(im.size, Image.Resampling.BILINEAR)
    ga = np.asarray(glow, np.float32)[..., None] / 255.0
    b = np.asarray(im.convert("RGB"), np.float32)
    c = np.array(color, np.float32)
    out = b + ga * c[None, None, :] * amount
    return _pil_from_float(out)


def light_grade(im, contrast=1.06, sat=0.92, warm=(1.05, 1.0, 0.94), black_pt=0.035):
    a = np.asarray(im.convert("RGB"), np.float32) / 255.0
    l = a @ np.array([0.299, 0.587, 0.114], np.float32)
    a = l[..., None] + (a - l[..., None]) * sat
    a = (a - 0.5) * contrast + 0.5 + 0.015
    a = np.clip((a - black_pt) / (1 - black_pt), 0, 1)
    a *= np.array(warm, np.float32)[None, None, :]
    return _pil_from_float(a * 255.0)


def tone_split(im, shadow=(8, 12, 18), high=(255, 236, 205), amt=0.18):
    a = np.asarray(im.convert("RGB"), np.float32) / 255.0
    l = (a @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
    s = np.array(shadow, np.float32) / 255.0
    h = np.array(high, np.float32) / 255.0
    out = a * (1 - amt) + (s * (1 - l) + h * l) * amt
    return _pil_from_float(out * 255.0)


# ----------------------------------------------------------------------------
# camera / crop
# ----------------------------------------------------------------------------
def crop_box_frac(im, cx, cy, frac, out_w, out_h, zoom=1.0, mode="width"):
    """Crop around normalised centre, fitted to out aspect, then resize."""
    sw, sh = im.size
    if mode == "width":
        cw = frac * sw
        ch = cw * out_h / float(out_w)
    else:
        ch = frac * sh
        cw = ch * out_w / float(out_h)
    cw /= zoom
    ch /= zoom
    if cw > sw:
        cw = sw
        ch = cw * out_h / float(out_w)
    if ch > sh:
        ch = sh
        cw = ch * out_w / float(out_h)
    x0 = min(max(0.0, cx * sw - cw / 2), sw - cw)
    y0 = min(max(0.0, cy * sh - ch / 2), sh - ch)
    return im.transform((out_w, out_h), Image.Transform.AFFINE,
                        (cw / out_w, 0, x0, 0, ch / out_h, y0),
                        resample=Image.Resampling.BICUBIC)


def ken_burns(im, out_w, out_h, t, dur, cx0, cy0, cx1, cy1, frac0, frac1,
              ease=True, mode="width"):
    u = clamp01(t / max(dur, 1e-6))
    if ease:
        u = ease_in_out(u)
    cx = lerp(cx0, cx1, u)
    cy = lerp(cy0, cy1, u)
    frac = lerp(frac0, frac1, u)
    return crop_box_frac(im, cx, cy, frac, out_w, out_h, mode=mode)


# ----------------------------------------------------------------------------
# analog texture overlays (precomputed once)
# ----------------------------------------------------------------------------
def make_grain_tiles(size=1024, count=3, seed=7):
    rng = np.random.default_rng(seed)
    tiles = []
    for _ in range(count):
        n = rng.standard_normal((size, size)).astype(np.float32)
        n = n + 0.55 * rng.standard_normal((size // 2, size // 2)).repeat(2, 0).repeat(2, 1)
        n = np.clip(0.5 + n * 0.16, 0, 1)
        rgb = np.stack([n * 1.0, n * 0.99, n * 0.96], axis=-1)
        tiles.append(Image.fromarray((rgb * 255).astype(np.uint8), "RGB"))
    return tiles


def make_vignette(w, h, strength=0.55, power=1.7):
    y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    r = np.sqrt(x ** 2 + (y * 1.06) ** 2) / math.sqrt(2.0)
    v = np.clip((r - 0.18) / 0.82, 0, 1) ** power
    alpha = np.clip(v * strength * 255, 0, 255).astype(np.uint8)
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 0:3] = BLACK
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, "RGBA")


def make_dust_sprites(seed=11, n=26):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        s = int(rng.integers(2, 9))
        pad = 10
        img = Image.new("RGBA", (s + 2 * pad, s + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        if i % 4 == 0:  # hair / fibre
            pts = [(pad + rng.uniform(0, s), pad + rng.uniform(0, s)) for _ in range(4)]
            d.line(pts, fill=(230, 220, 200, int(rng.integers(90, 190))), width=1)
        else:
            a = int(rng.integers(70, 210))
            col = (238, 228, 208, a) if i % 3 else (24, 20, 18, a)
            d.ellipse([pad, pad, pad + s, pad + s * rng.uniform(0.5, 1.0)], fill=col)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
        out.append(img)
    return out


def make_light_leak(w, h, seed=3, color=(255, 150, 70), strength=0.8):
    rng = np.random.default_rng(seed)
    hh, ww = h // 4, w // 4
    y, x = np.mgrid[0:hh, 0:ww].astype(np.float32)
    cx = rng.uniform(0.0, 1.0) * ww
    cy = rng.uniform(0.0, 1.0) * hh
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    fall = np.clip(1.0 - r / (ww * 0.85), 0, 1) ** 2.1
    streak = np.clip(1.0 - np.abs(y - cy) / (hh * 0.5), 0, 1) ** 3.0
    v = np.clip(fall * 0.9 + streak * 0.35, 0, 1) * strength
    rgb = np.zeros((hh, ww, 3), np.float32)
    rgb[..., 0] = color[0] * v
    rgb[..., 1] = color[1] * v
    rgb[..., 2] = color[2] * v
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").resize(
        (w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(26))
    return img


def add_grain(im, tiles, frame_idx, amount=0.30, seed=0):
    rng = np.random.default_rng(seed + frame_idx * 17)
    tile = tiles[frame_idx % len(tiles)]
    ox = int(rng.integers(0, tile.width - im.width % tile.width if tile.width > im.width else 1))
    oy = int(rng.integers(0, max(1, tile.height - min(im.height, tile.height))))
    t = tile.crop((ox % max(1, tile.width - min(im.width, tile.width)),
                   oy, ox % max(1, tile.width - min(im.width, tile.width)) + min(im.width, tile.width),
                   oy + min(im.height, tile.height)))
    if t.size != im.size:
        t = t.resize(im.size, Image.Resampling.NEAREST)
    b = np.asarray(im, np.float32) / 255.0
    g = np.asarray(t, np.float32) / 255.0
    # overlay blend, biased toward mid-grey
    out = np.where(b < 0.5, 2 * b * g, 1 - 2 * (1 - b) * (1 - g))
    out = b * (1 - amount) + out * amount
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8), "RGB")


def add_dust(im, sprites, frame_idx, seed=5, density=3, area=None):
    rng = np.random.default_rng(seed + frame_idx * 31)
    img = im.convert("RGBA")
    x0, y0, x1, y1 = area if area else (0, 0, im.width, im.height)
    k = int(rng.integers(max(1, density - 1), density + 2))
    for _ in range(k):
        sp = sprites[int(rng.integers(0, len(sprites)))]
        px = int(rng.uniform(x0, max(x0 + 1, x1 - sp.width)))
        py = int(rng.uniform(y0, max(y0 + 1, y1 - sp.height)))
        img.alpha_composite(sp, (px, py))
    return img.convert("RGB")


def gate_weave(im, frame_idx, amp=1.0):
    rng = np.random.default_rng(frame_idx * 3 + 1)
    dx = int(round(rng.normal(0, 0.8) * amp))
    dy = int(round(rng.normal(0, 1.1) * amp))
    if dx == 0 and dy == 0:
        return im
    return im.transform(im.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy),
                        resample=Image.Resampling.BILINEAR)


def flicker_gain(frame_idx, base=1.0, amount=0.012, seed=1):
    rng = np.random.default_rng(seed + frame_idx // 2)
    slow = math.sin(frame_idx * 0.09) * 0.4
    return base + amount * (rng.normal() + slow)


def apply_gain(im, gain):
    if abs(gain - 1.0) < 0.002:
        return im
    a = np.asarray(im.convert("RGB"), np.float32) * gain
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


def scratch_lines(im, frame_idx, seed=9, count=1, alpha=0.35):
    rng = np.random.default_rng(seed + frame_idx * 13)
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(count):
        if rng.uniform() < 0.55:
            x = rng.uniform(0.04, 0.96) * im.width
            w = 1 if rng.uniform() < 0.7 else 2
            a = int(255 * alpha * rng.uniform(0.4, 1.0))
            col = (232, 224, 205, a) if rng.uniform() < 0.6 else (18, 14, 12, a)
            d.line([(x, 0), (x + rng.uniform(-6, 6), im.height)], fill=col, width=w)
    return Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")



# ----------------------------------------------------------------------------
# framing primitives
# ----------------------------------------------------------------------------
def rounded_mask(w, h, r, ss=2):
    m = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=r * ss, fill=255)
    return m.resize((w, h), Image.Resampling.LANCZOS)


def photo_card(photo, w, h, radius=10, border=6, border_col=(12, 12, 13), shadow=34,
               rotate=0.0):
    """A physical print: photo, dark border, drop shadow, optional tilt."""
    inner = photo.resize((w, h), Image.Resampling.LANCZOS)
    card = Image.new("RGBA", (w + 2 * border, h + 2 * border), (0, 0, 0, 0))
    frame = Image.new("RGBA", card.size, (*border_col, 255))
    frame.paste(inner, (border, border))
    m = rounded_mask(*card.size, radius + border)
    frame.putalpha(m)
    if shadow > 0:
        sh = Image.new("RGBA", (card.width + 4 * shadow, card.height + 4 * shadow), (0, 0, 0, 0))
        sh.alpha_composite(frame, (2 * shadow, 2 * shadow))
        sh = sh.filter(ImageFilter.GaussianBlur(shadow * 0.55))
        a = np.asarray(sh, np.float32)
        a[..., 0:3] = 3
        a[..., 3] *= 0.75
        shadow_img = Image.fromarray(a.astype(np.uint8), "RGBA")
        out = Image.new("RGBA", sh.size, (0, 0, 0, 0))
        out.alpha_composite(shadow_img)
        out.alpha_composite(frame, (2 * shadow, 2 * shadow))
    else:
        out = frame
    if abs(rotate) > 0.01:
        out = out.rotate(rotate, resample=Image.Resampling.BICUBIC, expand=True)
    return out


def film_strip_frame(w, h, hole_h=14, hole_w=22, gap=14, top=34, bottom=34,
                     bar=(9, 9, 10), hole=(232, 224, 205), date_code=None, roll="ROLL 06"):
    """8mm-style frame: sprocket bars above and below the picture."""
    total_h = h + top + bottom
    img = Image.new("RGBA", (w, total_h), (*bar, 255))
    d = ImageDraw.Draw(img)
    for i, y in enumerate([top // 2 - hole_h // 2, h + top + bottom // 2 - hole_h // 2]):
        x = gap
        while x < w - hole_w:
            d.rounded_rectangle([x, y, x + hole_w, y + hole_h], radius=3, fill=(*hole, 255))
            x += hole_w + gap
    photo = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    return img, photo


def draw_film_border(canvas, box, color=(232, 224, 205), alpha=0.9, holes=True,
                     date_code=None, label=None, hole_count=14):
    """Draw sprocket rails + archive markings around a picture box on canvas."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(canvas)
    rail = 34
    for yy in (y0 - rail, y1 + 2):
        d.rectangle([x0, yy, x1, yy + rail - 2], fill=(8, 8, 9))
        if holes:
            n = hole_count
            step = (x1 - x0) / float(n)
            hw = step * 0.44
            for i in range(n):
                hx = x0 + i * step + (step - hw) / 2
                d.rounded_rectangle([hx, yy + 9, hx + hw, yy + 25], radius=4,
                                    fill=(*color,))
    if date_code:
        sp = TYPE.get(date_code, "sans_medium", 15, (236, 210, 160), tracking=2.2)
        paste(canvas, sp, x0 + 18, y1 + rail + 6, alpha=alpha)
    if label:
        sp = TYPE.get(label, "sans_medium", 15, (236, 210, 160), tracking=2.2)
        paste(canvas, sp, x1 - 18, y1 + rail + 6, alpha=alpha, anchor="tr")


def crt_monitor(screen_img, u, label="ARCHIVE · 2025", bezel=(28, 29, 31),
                phosphor=(180, 226, 190), glow_amt=0.5, scan_alpha=0.20):
    """Wrap an image inside a vintage CRT monitor with scanlines + wobble."""
    sw, sh = screen_img.size
    arr = np.asarray(screen_img.convert("RGB"), np.float32) / 255.0
    a = desaturate(screen_img, 0.85, warm=(0.92, 1.02, 0.96))
    b = np.asarray(a, np.float32) / 255.0
    g = b @ np.array([0.3, 0.59, 0.11], np.float32)
    phosph = np.array(phosphor, np.float32) / 255.0
    b = np.clip(g[..., None] * phosph[None, None, :] * 1.12 + 0.015, 0, 1)
    # horizontal wobble by bands
    t = u
    bands = 40
    bh = max(1, sh // bands)
    for i in range(bands):
        amp = (math.sin(i * 0.7 + t * 9.0) + 0.4 * math.sin(i * 2.3 - t * 14.0)) * 1.8
        a0, a1 = i * bh, min(sh, (i + 1) * bh)
        if a0 >= sh:
            break
        row = b[a0:a1]
        sh_amt = int(round(amp))
        if sh_amt:
            row = np.roll(row, sh_amt, axis=1)
            b[a0:a1] = row
    # scanlines
    y = np.arange(sh)
    line = (1.0 - scan_alpha * (0.5 + 0.5 * np.cos(2 * math.pi * y / 3.0)))[:, None, None]
    b *= line
    # rolling bright band
    roll_y = (t * 0.35 % 1.3 - 0.15) * sh
    yb = np.exp(-((y - roll_y) ** 2) / (2 * (sh * 0.045) ** 2))[:, None, None]
    b = np.clip(b + yb * 0.10, 0, 1)
    # chroma bleed
    b[..., 0] = np.roll(b[..., 0], 2, axis=1)
    b[..., 2] = np.roll(b[..., 2], -2, axis=1)
    screen = Image.fromarray((b * 255).astype(np.uint8), "RGB")
    # bloom
    screen = screen.filter(ImageFilter.GaussianBlur(0.4))
    bright = np.asarray(screen.convert("L"), np.float32) / 255.0
    bloom = Image.fromarray((np.clip(bright - 0.6, 0, 1) * 255 / 0.4).astype(np.uint8))
    bloom = bloom.filter(ImageFilter.GaussianBlur(12)).convert("RGB")
    bl = np.asarray(bloom, np.float32) / 255.0
    b2 = np.asarray(screen, np.float32) / 255.0
    screen = Image.fromarray(np.clip((1 - (1 - b2) * (1 - bl * glow_amt)) * 255, 0, 255).astype(np.uint8))
    # vignette inside the tube
    screen = Image.composite(screen, Image.new("RGB", screen.size, (2, 4, 3)),
                             Image.fromarray((np.asarray(make_vignette(sw, sh, 0.85).getchannel("A"))).astype(np.uint8)).point(lambda v: 255 - v))
    # bezel
    pad = int(sw * 0.055)
    bot = int(sh * 0.11)
    bw, bh2 = sw + 2 * pad, sh + pad + bot
    mon = Image.new("RGBA", (bw, bh2), (*bezel, 255))
    d = ImageDraw.Draw(mon)
    d.rounded_rectangle([0, 0, bw - 1, bh2 - 1], radius=int(pad * 0.9), fill=(*bezel, 255))
    d.rounded_rectangle([2, 2, bw - 3, bh2 - 3], radius=int(pad * 0.8), outline=(58, 58, 60, 255), width=2)
    d.rounded_rectangle([pad - 5, pad - 5, pad + sw + 4, pad + sh + 4], radius=18, fill=(6, 7, 7, 255))
    sm = rounded_mask(sw, sh, 22)
    mon.paste(screen, (pad, pad), sm)
    # glass sheen
    sheen = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    ds = ImageDraw.Draw(sheen)
    ds.polygon([(0, 0), (sw * 0.55, 0), (0, sh * 0.42)], fill=(255, 255, 255, 16))
    sheen = sheen.filter(ImageFilter.GaussianBlur(8))
    mon.alpha_composite(Image.composite(sheen, Image.new("RGBA", (sw, sh), (0, 0, 0, 0)), sm), (pad, pad))
    # bezel label + power LED
    lab = TYPE.get(label, "sans_medium", max(11, int(sw * 0.017)), (150, 152, 150), tracking=2.4)
    paste(mon, lab, pad + 4, sh + pad + bot * 0.42)
    led = (int(pad + sw - 20), int(sh + pad + bot * 0.5))
    d.ellipse([led[0], led[1], led[0] + 7, led[1] + 7], fill=(120, 24, 22, 255))
    d.ellipse([led[0] + 2, led[1] + 2, led[0] + 5, led[1] + 5], fill=(255, 96, 70, 255))
    for k in range(2):
        cx = pad + sw - 54 + k * 16
        d.ellipse([cx, sh + pad + bot * 0.46, cx + 6, sh + pad + bot * 0.46 + 6],
                  outline=(90, 90, 92, 255), width=1)
    return mon


def halftone(im, cell=5, angle=28, ink=(34, 30, 26), paper=(228, 219, 198)):
    """Printed halftone look."""
    g = np.asarray(im.convert("L"), np.float32) / 255.0
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    u = (xx * ca + yy * sa)
    v = (-xx * sa + yy * ca)
    gu = (np.sin(2 * math.pi * u / cell) * 0.5 + 0.5)
    gv = (np.sin(2 * math.pi * v / cell) * 0.5 + 0.5)
    dot = (gu * gv) ** 0.75
    thresh = 1.0 - g
    m = np.clip((dot - thresh * 0.92) * 2.6 + 0.45, 0, 1)
    ink_c = np.array(ink, np.float32)
    paper_c = np.array(paper, np.float32)
    out = paper_c[None, None, :] * (1 - m[..., None]) + ink_c[None, None, :] * m[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def paper_texture(w, h, seed=21, base=(226, 217, 197)):
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((h, w)).astype(np.float32)
    n = np.clip(n * 0.06, -1, 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blotch = (np.sin(xx / 130.0) * np.sin(yy / 170.0) * 0.5 +
              np.sin((xx + yy) / 61.0) * 0.25)
    shade = 1.0 + n * 0.5 + blotch * 0.035
    c = np.array(base, np.float32)
    out = c[None, None, :] * shade[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def torn_paper_mask(w, h, seed=4, rough=8):
    rng = np.random.default_rng(seed)
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    pts = []
    n = max(8, w // 28)
    for i in range(n):  # top edge
        pts.append((i * w / (n - 1), rng.uniform(0, rough)))
    m2 = max(6, h // 40)
    for i in range(m2):  # right edge
        pts.append((w - 1 - rng.uniform(0, rough), i * h / (m2 - 1)))
    for i in range(n):
        pts.append((w - i * w / (n - 1), h - 1 - rng.uniform(0, rough)))
    for i in range(m2):
        pts.append((rng.uniform(0, rough), h - i * h / (m2 - 1)))
    d.polygon(pts, fill=255)
    return m.filter(ImageFilter.GaussianBlur(1.2))


def paper_print(photo, w, h, seed=6, rotate=-1.6, border=14, gap=0,
                paper=(230, 221, 202), ink=(46, 40, 33), shadow=26, halo=0.10,
                halftone_mix=0.10, stamp=None, photo_scale=1.0):
    """Physical archive print: photographic image, paper border, ink texture,
    pin-light halo and a soft drop shadow.

    Returns an RGBA sprite whose centre is the centre of the print.
    """
    ph = photo.resize((w, h), Image.Resampling.LANCZOS).convert("RGB")
    a = np.asarray(ph, np.float32)
    # paper-print ink absorption: gentle lift in shadows, warm highlights
    a = a * 0.94 + 6.0
    a[..., 0] *= 1.03
    a[..., 2] *= 0.97
    ph = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")
    # filmic print grade: lifted blacks, soft highlight roll-off
    a = np.asarray(ph, np.float32) / 255.0
    a = np.clip((a - 0.035) / 0.965, 0, 1)
    a = a * a * (3 - 2 * a) * 0.35 + a * 0.65
    a = 1.0 - (1.0 - a) ** 1.02
    ph = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8), "RGB")
    if halftone_mix > 0:
        ht = halftone(ph, cell=9, angle=34, ink=ink, paper=(246, 240, 226))
        mix = np.asarray(ph, np.float32) * (1 - halftone_mix) + \
              np.asarray(ht, np.float32) * halftone_mix
        ph = Image.fromarray(np.clip(mix, 0, 255).astype(np.uint8), "RGB")
    # paper sheet
    sheet_w, sheet_h = w + 2 * border + 2 * gap, h + 2 * border + 2 * gap
    sheet = paper_texture(sheet_w, sheet_h, seed=seed, base=paper)
    sa = np.asarray(sheet, np.float32)
    # subtle speckle + edge stain
    sheet = Image.fromarray(np.clip(sa, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    sheet.paste(ph, (border + gap, border + gap))
    d = ImageDraw.Draw(sheet)
    # plate mark line around the photo
    d.rectangle([border + gap - 2, border + gap - 2, border + gap + w + 1,
                 border + gap + h + 1], outline=(96, 84, 66, 120), width=1)
    # handwritten index on the border
    sp = TYPE.get(f"ARCHIVE · {seed:02d}", "sans_medium", max(9, int(border * 0.62)),
                  (92, 78, 60), tracking=1.8)
    if sp.width < sheet_w - 30:
        sheet.alpha_composite(sp, (border + gap, max(2, border + gap - sp.height - 3)))
    if stamp:
        seal(sheet, stamp, int(border + gap + w * 0.76), int(border + gap + h * 0.82),
             int(min(w, h) * 0.13))
    # torn / deckled edge
    mask = torn_paper_mask(sheet_w, sheet_h, seed=seed, rough=5)
    sheet.putalpha(mask)
    # assembly with halo + shadow
    pad = int(shadow * 2.2)
    out = Image.new("RGBA", (sheet_w + 2 * pad, sheet_h + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
    sh.alpha_composite(sheet, (pad, pad))
    sh = sh.filter(ImageFilter.GaussianBlur(shadow * 0.45))
    arr = np.asarray(sh, np.float32)
    arr[..., 0:3] = 2
    arr[..., 3] *= 0.62
    out.alpha_composite(Image.fromarray(arr.astype(np.uint8), "RGBA"))
    if halo > 0:
        hl = Image.new("RGBA", out.size, (0, 0, 0, 0))
        hl.alpha_composite(sheet, (pad, pad))
        hl = hl.filter(ImageFilter.GaussianBlur(shadow * 0.9))
        ha = np.asarray(hl, np.float32)
        ha[..., 0:3] = (255, 226, 168)
        ha[..., 3] *= halo
        out.alpha_composite(Image.fromarray(ha.astype(np.uint8), "RGBA"))
    out.alpha_composite(sheet, (pad, pad))
    photo_off = (pad + border + gap, pad + border + gap)
    if abs(rotate) > 0.01:
        out = out.rotate(rotate, resample=Image.Resampling.BICUBIC,
                         expand=True, center=(out.width / 2, out.height / 2))
    out._photo_off = photo_off  # type: ignore[attr-defined]
    out._photo_size = (w, h)    # type: ignore[attr-defined]
    out._rot = rotate           # type: ignore[attr-defined]
    return out


def print_point(sprite, sx, sy, px, py):
    """Map a point inside the photo of a print sprite to canvas coordinates.

    The sheet is centred in the sprite before rotation, so the photo centre is
    the sprite centre; rotation is applied about that centre.
    """
    w, h = getattr(sprite, "_photo_size", (sprite.width, sprite.height))
    rot = math.radians(getattr(sprite, "_rot", 0.0))
    cx, cy = sprite.width / 2.0, sprite.height / 2.0
    dx, dy = px - w / 2.0, py - h / 2.0
    ca, sa = math.cos(rot), math.sin(rot)
    rx, ry = dx * ca - dy * sa, dx * sa + dy * ca
    return sx + cx + rx, sy + cy + ry


# ----------------------------------------------------------------------------
# annotation overlays
# ----------------------------------------------------------------------------
def red_circle(canvas, cx, cy, rx, ry, progress=1.0, color=CRIMSON, width=5,
               wobble=1.0, seed=12, alpha=0.92, arrow=None):
    """Hand-drawn red ink ellipse, drawn progressively (0..1)."""
    if progress <= 0.01:
        return
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rng = np.random.default_rng(seed)
    total = int(2 * math.pi * max(rx, ry))
    steps = max(48, total // 3)
    end = int(steps * clamp01(progress))
    pts = []
    for i in range(end + 1):
        a = -math.pi * 0.62 + (i / steps) * (2 * math.pi * 1.04)
        r = 1.0 + 0.012 * math.sin(a * 3.1 + seed) + rng.normal(0, 0.0016) * wobble
        pts.append((cx + math.cos(a) * rx * r, cy + math.sin(a) * ry * r))
    w = max(2, int(width * (1.0 + 0.18 * rng.uniform(-1, 1))))
    if len(pts) > 1:
        d.line(pts, fill=(*color, int(255 * alpha)), width=w, joint="curve")
        d.line([(p[0] + 2, p[1] + 1) for p in pts], fill=(*color, int(255 * alpha * 0.28)), width=1)
    if arrow and progress > 0.85:
        ax, ay = arrow
        d.polygon([(ax, ay), (ax - 26, ay - 10), (ax - 12, ay - 30)], fill=(*color, 235))
    canvas.alpha_composite(layer)


def highlighter(canvas, x, y, w, h, progress=1.0, color=(232, 178, 74), alpha=0.42,
                seed=5, skew=0.22):
    if progress <= 0.0:
        return
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ww = int(w * clamp01(progress))
    rng = np.random.default_rng(seed)
    pts = [
        (x, y + h * 0.10),
        (x + ww, y - h * 0.02 + rng.uniform(-2, 2)),
        (x + ww + h * skew, y + h * 0.92),
        (x + h * 0.16, y + h * 0.98 + rng.uniform(-2, 2)),
    ]
    d.polygon(pts, fill=(*color, int(255 * alpha)))
    layer = layer.filter(ImageFilter.GaussianBlur(1.2))
    canvas.alpha_composite(layer)


def seal(canvas, text, cx, cy, r, color=CRIMSON, alpha=0.85, rotate=-9):
    layer = Image.new("RGBA", (r * 2 + 20, r * 2 + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    c = (r + 10, r + 10)
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=(*color, int(255 * alpha)), width=max(2, r // 12))
    d.ellipse([c[0] - r * 0.86, c[1] - r * 0.86, c[0] + r * 0.86, c[1] + r * 0.86],
              outline=(*color, int(255 * alpha * 0.7)), width=1)
    sp = TYPE.get(text, "sans_bold", max(10, int(r * 0.28)), color, tracking=1.6)
    paste(layer, sp, c[0], c[1], alpha=alpha, anchor="mc")
    # ink speckle
    rng = np.random.default_rng(3)
    px = np.array(layer)
    yy, xx = np.mgrid[0:layer.height, 0:layer.width]
    rr = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2)
    inside = rr < r
    noise = rng.uniform(0, 1, inside.sum()) < 0.10
    sub = px[inside]
    sub[noise, 3] = (sub[noise, 3] * 0.35).astype(np.uint8)
    px[inside] = sub
    layer = Image.fromarray(px, "RGBA").rotate(rotate, resample=Image.Resampling.BICUBIC, expand=False)
    layer = layer.filter(ImageFilter.GaussianBlur(0.4))
    canvas.alpha_composite(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)))


def arrow_annot(canvas, x0, y0, x1, y1, progress=1.0, color=CRIMSON, width=4):
    if progress <= 0.01:
        return
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ex = lerp(x0, x1, clamp01(progress))
    ey = lerp(y0, y1, clamp01(progress))
    d.line([(x0, y0), (ex, ey)], fill=(*color, 220), width=width)
    ang = math.atan2(ey - y0, ex - x0)
    L = 26
    for s in (-0.5, 0.5):
        d.line([(ex, ey), (ex - L * math.cos(ang + s), ey - L * math.sin(ang + s))],
               fill=(*color, 230), width=width)
    canvas.alpha_composite(layer)


def timeline_strip(canvas, x, y, w, progress, marks, color=GOLD, ink=IVORY,
                   red=CRIMSON, label_size=15, active=None):
    """Documentary date rail — used as a chapter motif."""
    if progress <= 0:
        return
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ww = int(w * clamp01(progress))
    d.line([(x, y), (x + ww, y)], fill=(*color, 210), width=2)
    for frac, txt in marks:
        mx = x + w * frac
        if mx > x + ww:
            continue
        d.line([(mx, y - 9), (mx, y + 9)], fill=(*color, 240), width=2)
        sp = TYPE.get(txt, "sans_medium", label_size, ink, tracking=2.0)
        paste(layer, sp, mx, y + 15, alpha=0.9, anchor="tc")
    if active is not None:
        ax = x + w * active
        d.polygon([(ax, y - 16), (ax - 7, y - 26), (ax + 7, y - 26)], fill=(*red, 255))
    canvas.alpha_composite(layer)


# ----------------------------------------------------------------------------
# kinetic type
# ----------------------------------------------------------------------------
def wipe_reveal(sprite, u, direction="l", soft=90):
    """Alpha-wipe a sprite with a soft leading edge."""
    u = clamp01(u)
    if u >= 0.999:
        return sprite
    if u <= 0.001:
        return None
    w, h = sprite.size
    a = np.asarray(sprite.getchannel("A"), np.float32)
    if direction == "l":
        edge = u * (w + soft)
        ramp = np.clip((edge - np.arange(w, dtype=np.float32)) / soft, 0, 1)
        mask = ramp[None, :]
    elif direction == "r":
        edge = u * (w + soft)
        ramp = np.clip((edge - np.arange(w, dtype=np.float32)[::-1]) / soft, 0, 1)
        mask = ramp[None, :]
    elif direction == "t":
        edge = u * (h + soft)
        ramp = np.clip((edge - np.arange(h, dtype=np.float32)) / soft, 0, 1)
        mask = ramp[:, None]
    else:
        edge = u * (h + soft)
        ramp = np.clip((edge - np.arange(h, dtype=np.float32)[::-1]) / soft, 0, 1)
        mask = ramp[:, None]
    out = sprite.copy()
    out.putalpha(Image.fromarray(np.clip(a * mask, 0, 255).astype(np.uint8)))
    return out


def type_in(canvas, sprite, x, y, t, t0, dur=0.6, rise=18, fade=0.35,
            mode="rise", anchor="tl", alpha=1.0):
    """Standard in-animation for a type sprite."""
    if t < t0:
        return
    k = clamp01((t - t0) / max(dur, 1e-6))
    a = clamp01((t - t0) / max(fade, 1e-6))
    sp = sprite
    if mode == "wipe":
        sp = wipe_reveal(sprite, ease_out(k, 2.4), "l")
        if sp is None:
            return
    elif mode == "wipe_t":
        sp = wipe_reveal(sprite, ease_out(k, 2.4), "t")
        if sp is None:
            return
    elif mode == "rise":
        y = y + (1.0 - ease_out(k, 3.0)) * rise
    elif mode == "scale":
        s = lerp(0.965, 1.0, ease_out(k, 3.0))
        sp = sprite.resize((max(1, int(sprite.width * s)), max(1, int(sprite.height * s))),
                           Image.Resampling.BILINEAR)
        x = x + (sprite.width - sp.width) / 2 if anchor in ("tc", "mc", "bc") else x
        a = clamp01((t - t0) / max(fade * 0.7, 1e-6))
    paste(canvas, sp, x, y, alpha=a * alpha, anchor=anchor)


def type_out(canvas, sprite, x, y, t, t0, dur=0.4, anchor="tl", drift=10):
    k = clamp01((t - t0) / max(dur, 1e-6))
    if k >= 1.0:
        return
    paste(canvas, sprite, x, y - drift * ease_in_out(k), alpha=1.0 - ease_in_out(k), anchor=anchor)


def chroma_split(sprite, dx=3, R=(255, 72, 72), C=(72, 220, 255)):
    """Return (base, red_layer, cyan_layer) for RGB-split compositing."""
    a = np.asarray(sprite, np.float32)
    red = a.copy()
    cyan = a.copy()
    red[..., 0] = np.clip(red[..., 0] * 0.25 + R[0] * 0.75, 0, 255)
    red[..., 1] *= 0.2
    red[..., 2] *= 0.2
    cyan[..., 0] *= 0.2
    cyan[..., 1] = np.clip(cyan[..., 1] * 0.3 + C[1] * 0.7, 0, 255)
    cyan[..., 2] = np.clip(cyan[..., 2] * 0.3 + C[2] * 0.7, 0, 255)
    return (sprite, Image.fromarray(red.astype(np.uint8), "RGBA"),
            Image.fromarray(cyan.astype(np.uint8), "RGBA"))


def glitch_text(canvas, sprite, x, y, t, t0, dur=0.5, anchor="tl", intensity=1.0):
    """RGB-split + slice jitter, settles into clean type."""
    if t < t0:
        return
    k = clamp01((t - t0) / dur)
    amt = (1.0 - ease_out(k, 2.0)) * intensity
    if amt < 0.04:
        paste(canvas, sprite, x, y, anchor=anchor)
        return
    base, red, cyan = chroma_split(sprite)
    dx = int(7 * amt)
    sub = canvas.crop((0, 0, canvas.width, canvas.height))
    # composite onto a working layer so the split can extend past bounds
    tmp = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    xa = x - (sprite.width // 2 if anchor in ("tc", "mc", "bc") else 0)
    ya = y - (sprite.height // 2 if anchor in ("ml", "mc", "mr") else 0)
    tmp.alpha_composite(red, (int(xa + dx), int(ya)))
    tmp.alpha_composite(cyan, (int(xa - dx), int(ya)))
    # slice jitter
    a = np.asarray(tmp)
    for _ in range(3 if amt > 0.4 else 1):
        yy = int(np.random.default_rng(int(t * 1000)).uniform(0, max(1, a.shape[0] - 40)))
        xx = int(np.random.default_rng(int(t * 977) + 3).uniform(-int(18 * amt), int(18 * amt)))
        a[yy:yy + 24] = np.roll(a[yy:yy + 24], xx, axis=1)
    tmp = Image.fromarray(a, "RGBA")
    tmp.alpha_composite(base, (int(xa), int(ya)))
    canvas.alpha_composite(tmp)


# ----------------------------------------------------------------------------
# v2 additions
# ----------------------------------------------------------------------------
def add_soft_grain(im, idx, amount=0.16, seed=101, scale=2):
    """Per-frame organic grain generated at reduced resolution."""
    w, h = im.size
    hh, ww = max(2, h // scale), max(2, w // scale)
    rng = np.random.default_rng(seed + idx * 7919)
    n = rng.standard_normal((hh, ww)).astype(np.float32)
    n = n * 0.5 + 0.25 * np.roll(n, 1, 1) + 0.25 * np.roll(n, 1, 0)
    n = np.clip(0.5 + n * 0.30, 0, 1)
    g = Image.fromarray((n * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
    b = np.asarray(im.convert("RGB"), np.float32) / 255.0
    gg = np.asarray(g, np.float32) / 255.0
    lum = b @ np.array([0.299, 0.587, 0.114], np.float32)
    detail = 0.35 + 0.9 * lum
    out = b + (gg[..., None] - 0.5) * (amount * 2.0) * detail[..., None]
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8), "RGB")


def soft_bloom(im, thresh=0.72, amount=0.22, radius=26):
    b = np.asarray(im.convert("RGB"), np.float32) / 255.0
    lum = b @ np.array([0.299, 0.587, 0.114], np.float32)
    m = np.clip((lum - thresh) / (1 - thresh), 0, 1) ** 1.2
    small = Image.fromarray((m * 255).astype(np.uint8)).resize(
        (max(2, im.width // 4), max(2, im.height // 4)), Image.Resampling.BILINEAR).filter(
        ImageFilter.GaussianBlur(radius / 4.0))
    halo = np.asarray(small.resize(im.size, Image.Resampling.BILINEAR), np.float32) / 255.0
    out = 1.0 - (1.0 - b) * (1.0 - halo[..., None] * amount)
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8), "RGB")


def filmic_curve(im, strength=1.0, lift=0.012, gamma=1.03):
    b = np.asarray(im.convert("RGB"), np.float32) / 255.0
    b = np.clip((b - lift) / (1.0 - lift), 0, 1)
    b = b ** gamma
    b = b * b * (3 - 2 * b) * 0.55 + b * 0.45
    return Image.fromarray(np.clip(b * 255, 0, 255).astype(np.uint8), "RGB")


def gate_scrape(im, idx, seed=44):
    """Occasional vertical 'gate scrapes' — sparse, wide, semi-transparent."""
    rng = np.random.default_rng(seed + idx)
    if rng.uniform() > 0.20:
        return im
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(int(rng.integers(1, 3))):
        x = rng.uniform(0.03, 0.97) * im.width
        w = rng.uniform(1.5, 5)
        d.rectangle([x, 0, x + w, im.height],
                    fill=(226, 210, 176, int(rng.uniform(10, 26))))
    return Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")



def crop_map(im, cx, cy, frac, out_w, out_h, mode="width"):
    """Mirror of crop_box_frac: returns (x0, y0, cw, ch) in source pixels."""
    sw, sh = im.size
    if mode == "width":
        cw = frac * sw
        ch = cw * out_h / float(out_w)
    else:
        ch = frac * sh
        cw = ch * out_w / float(out_h)
    if cw > sw:
        cw = sw
        ch = cw * out_h / float(out_w)
    if ch > sh:
        ch = sh
        cw = ch * out_w / float(out_h)
    x0 = min(max(0.0, cx * sw - cw / 2), sw - cw)
    y0 = min(max(0.0, cy * sh - ch / 2), sh - ch)
    return x0, y0, cw, ch, sw, sh


def to_sprite(px_norm, py_norm, cmap, out_w, out_h):
    """Source-normalised point -> sprite pixel coordinates for a crop."""
    x0, y0, cw, ch = cmap
    return (int(round((px_norm * 1.0 - x0) / cw * out_w)),
            int(round((py_norm * 1.0 - y0) / ch * out_h)))
