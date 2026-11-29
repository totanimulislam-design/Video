import argparse
import os
import subprocess
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import uharfbuzz as hb
import freetype
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

BUILD_DIR = os.environ.get("VIDEO_BUILD_DIR", "/tmp/video_build")
FONT_DIR = os.path.join(BUILD_DIR, "fonts")

FPS = 25
DURATION = 62.0
TOTAL_FRAMES = int(FPS * DURATION)

C_BG_DARK = (7, 25, 17)
C_EMERALD = (20, 56, 40)
C_GOLD = (232, 194, 102)
C_GOLD_BRIGHT = (247, 219, 142)
C_IVORY = (251, 249, 244)
C_MINT_SOFT = (218, 232, 223)


def ensure_fonts():
    os.makedirs(FONT_DIR, exist_ok=True)
    for name, wght in [("Regular", 400), ("Medium", 500), ("SemiBold", 600), ("Bold", 700), ("ExtraBold", 800)]:
        dst = os.path.join(FONT_DIR, f"NotoSansBengali-{name}.ttf")
        if not os.path.exists(dst):
            tt = TTFont("fonts/NotoSansBengali.ttf")
            inst = instantiateVariableFont(tt, {"wght": wght, "wdth": 100})
            inst.save(dst)


class TextRenderer:
    """HarfBuzz + FreeType renderer supporting Bengali conjuncts and Latin typography."""

    def __init__(self):
        ensure_fonts()
        self.fonts = {}
        fallback_sans = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        fallback_serif = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
        font_map = {
            "bn_regular": os.path.join(FONT_DIR, "NotoSansBengali-Regular.ttf"),
            "bn_medium": os.path.join(FONT_DIR, "NotoSansBengali-Medium.ttf"),
            "bn_semibold": os.path.join(FONT_DIR, "NotoSansBengali-SemiBold.ttf"),
            "bn_bold": os.path.join(FONT_DIR, "NotoSansBengali-Bold.ttf"),
            "bn_extrabold": os.path.join(FONT_DIR, "NotoSansBengali-ExtraBold.ttf"),
            "serif_semibold": os.path.join(FONT_DIR, "CormorantGaramond-SemiBold.ttf") if os.path.exists(os.path.join(FONT_DIR, "CormorantGaramond-SemiBold.ttf")) else fallback_serif,
            "serif_bold": os.path.join(FONT_DIR, "CormorantGaramond-Bold.ttf") if os.path.exists(os.path.join(FONT_DIR, "CormorantGaramond-Bold.ttf")) else fallback_serif,
            "sans_medium": os.path.join(FONT_DIR, "PlusJakartaSans-Medium.ttf") if os.path.exists(os.path.join(FONT_DIR, "PlusJakartaSans-Medium.ttf")) else fallback_sans,
            "sans_bold": os.path.join(FONT_DIR, "PlusJakartaSans-Bold.ttf") if os.path.exists(os.path.join(FONT_DIR, "PlusJakartaSans-Bold.ttf")) else fallback_sans,
        }
        for key, path in font_map.items():
            with open(path, "rb") as f:
                data = f.read()
            blob = hb.Blob(data)
            face = hb.Face(blob)
            self.fonts[key] = (hb.Font(face), face.upem, freetype.Face(path))

    def render_line(self, text, font_key, px_size, color=C_IVORY, tracking=0.0, shadow=True, ss=2):
        hb_font, upem, ft_face = self.fonts[font_key]
        big_px = int(round(px_size * ss))

        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf)
        infos = buf.glyph_infos
        positions = buf.glyph_positions

        ft_face.set_pixel_sizes(0, big_px)
        scale = big_px / upem
        pen_x = 0.0
        pen_y = 0.0
        glyphs = []
        extra_adv = tracking * ss
        for i, (info, pos) in enumerate(zip(infos, positions)):
            gid = info.codepoint
            x = pen_x + pos.x_offset * scale
            y = pen_y - pos.y_offset * scale
            ft_face.load_glyph(gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
            slot = ft_face.glyph
            bmp = slot.bitmap
            arr = np.array(bmp.buffer, dtype=np.uint8).reshape((bmp.rows, bmp.width)) if bmp.rows and bmp.width else None
            glyphs.append((int(round(x + slot.bitmap_left)), int(round(y - slot.bitmap_top)), arr))
            pen_x += pos.x_advance * scale + (extra_adv if i < len(infos) - 1 else 0.0)
            pen_y -= pos.y_advance * scale

        valid = [g for g in glyphs if g[2] is not None]
        if not valid:
            return Image.new("RGBA", (10, 10), (0, 0, 0, 0))

        min_x = min(g[0] for g in valid)
        max_x = max(g[0] + g[2].shape[1] for g in valid)
        min_y = min(g[1] for g in valid)
        max_y = max(g[1] + g[2].shape[0] for g in valid)
        pad = 24 * ss
        w = max_x - min_x + 2 * pad
        h = max_y - min_y + 2 * pad
        alpha = np.zeros((h, w), dtype=np.float32)

        for gx, gy, arr in valid:
            ox, oy = gx - min_x + pad, gy - min_y + pad
            gh, gw = arr.shape
            src = arr.astype(np.float32) / 255.0
            dst = alpha[oy : oy + gh, ox : ox + gw]
            alpha[oy : oy + gh, ox : ox + gw] = src + dst * (1.0 - src)

        fg = np.zeros((h, w, 4), dtype=np.uint8)
        fg[..., 0], fg[..., 1], fg[..., 2] = color
        fg[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        fg_img = Image.fromarray(fg, "RGBA")

        if shadow:
            sh = np.zeros((h, w, 4), dtype=np.uint8)
            sh[..., 0], sh[..., 1], sh[..., 2] = 3, 10, 7
            sh[..., 3] = np.clip(alpha * 220.0, 0, 255).astype(np.uint8)
            sh_img = Image.fromarray(sh, "RGBA").filter(ImageFilter.GaussianBlur(radius=3.8 * ss))
            comp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            comp.alpha_composite(sh_img, (0, int(2.5 * ss)))
            comp.alpha_composite(fg_img, (0, 0))
            out_img = comp
        else:
            out_img = fg_img

        bbox = out_img.getbbox()
        if bbox:
            m = 6 * ss
            out_img = out_img.crop((max(0, bbox[0] - m), max(0, bbox[1] - m), min(w, bbox[2] + m), min(h, bbox[3] + m)))
        return out_img.resize((max(1, int(round(out_img.width / ss))), max(1, int(round(out_img.height / ss)))), Image.Resampling.LANCZOS)


def ease_in_out(u):
    u = max(0.0, min(1.0, float(u)))
    return 0.5 - 0.5 * np.cos(np.pi * u)


def ease_out_cubic(u):
    u = max(0.0, min(1.0, float(u)))
    return 1.0 - (1.0 - u) ** 3


def load_graded_photos():
    specs = {
        "1.jpeg":  {"contrast": 1.05, "color": 1.03, "bright": 1.00, "rgb": (1.01, 1.00, 0.98)},
        "2.jpeg":  {"contrast": 1.05, "color": 1.02, "bright": 1.00, "rgb": (1.01, 1.00, 0.98)},
        "3.jpeg":  {"contrast": 1.04, "color": 1.02, "bright": 1.00, "rgb": (1.01, 1.00, 0.98)},
        "4.jpeg":  {"contrast": 1.06, "color": 1.04, "bright": 0.96, "rgb": (1.02, 1.00, 0.96)},
        "6.jpeg":  {"contrast": 1.06, "color": 1.04, "bright": 0.99, "rgb": (1.01, 1.00, 0.98)},
        "7.jpeg":  {"contrast": 1.05, "color": 1.02, "bright": 0.99, "rgb": (1.01, 1.00, 0.98)},
        "8.jpeg":  {"contrast": 1.06, "color": 1.03, "bright": 1.00, "rgb": (1.02, 1.00, 0.97)},
        "10.jpeg": {"contrast": 1.06, "color": 1.03, "bright": 1.00, "rgb": (1.01, 1.00, 0.98)},
    }
    photos = {}
    for name, s in specs.items():
        im = Image.open(f"images/{name}").convert("RGB")
        if s["bright"] != 1.0:
            im = ImageEnhance.Brightness(im).enhance(s["bright"])
        if s["contrast"] != 1.0:
            im = ImageEnhance.Contrast(im).enhance(s["contrast"])
        if s["color"] != 1.0:
            im = ImageEnhance.Color(im).enhance(s["color"])
        arr = np.asarray(im, dtype=np.float32)
        arr[..., 0] *= s["rgb"][0]
        arr[..., 1] *= s["rgb"][1]
        arr[..., 2] *= s["rgb"][2]
        if name == "4.jpeg":
            over = np.maximum(0.0, arr - 228.0)
            arr = np.where(arr > 228.0, 228.0 + over * 0.45, arr)
        photos[name] = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    return photos


def sample_camera_crop(src_img, out_w, out_h, cx, cy, size_frac, mode="width"):
    sw, sh = src_img.size
    aspect_out = out_w / float(out_h)
    if mode == "width":
        cw = size_frac * sw
        ch = cw / aspect_out
    else:
        ch = size_frac * sh
        cw = ch * aspect_out
    x0 = max(0.0, min(sw - cw, cx * sw - cw * 0.5))
    y0 = max(0.0, min(sh - ch, cy * sh - ch * 0.5))
    return src_img.transform(
        (out_w, out_h), Image.Transform.AFFINE,
        (cw / float(out_w), 0.0, x0, 0.0, ch / float(out_h), y0),
        resample=Image.Resampling.BICUBIC,
    )


def make_framed_vertical_shot(src_img, blur_bg, out_w, out_h, u, pan_start, pan_end, win_y=360, win_h=780, src_crop=None):
    sw, sh = src_img.size
    if src_crop is not None:
        x0f, y0f, x1f, y1f = src_crop
        work = src_img.crop((int(x0f * sw), int(y0f * sh), int(x1f * sw), int(y1f * sh)))
    else:
        work = src_img
    ww, wh = work.size
    z = 1.0 + 0.06 * (pan_end - pan_start) * ease_in_out(u)
    cw = ww / max(z, 1.0)
    ch = cw / (out_w / float(win_h))
    if ch > wh:
        ch = wh
        cw = ch * (out_w / float(win_h))
    x0 = max(0.0, min(ww - cw, 0.5 * ww - cw * 0.5))
    y0 = max(0.0, min(wh - ch, 0.5 * wh - ch * 0.5))
    fg = work.transform(
        (out_w, win_h), Image.Transform.AFFINE,
        (cw / out_w, 0.0, x0, 0.0, ch / win_h, y0),
        resample=Image.Resampling.BICUBIC,
    )
    canvas = blur_bg.copy()
    canvas.paste(fg, (0, win_y))
    arr = np.asarray(canvas, dtype=np.uint8).copy()
    arr[win_y - 2 : win_y, :, :] = C_GOLD
    arr[win_y + win_h : win_y + win_h + 2, :, :] = C_GOLD
    return Image.fromarray(arr, "RGB")


def create_vignette_mask(w, h, strength=0.22):
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = (x * 0.92) ** 2 + (y * 1.05) ** 2
    vig = np.clip((r2 - 0.35) / 1.15, 0.0, 1.0) ** 1.4
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 5, 15, 10
    rgba[..., 3] = np.clip(vig * strength * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def create_bottom_scrim(w, h, y_start, max_alpha=0.92):
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 5, 20, 14
    ys = np.arange(h, dtype=np.float32)
    t = np.clip((ys - y_start) / max(1.0, h - y_start), 0.0, 1.0)
    rgba[..., 3] = ((t ** 1.15) * max_alpha * 255.0)[:, None].astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def create_emerald_card_backdrop(x0, y0, x1, y1, radius=20, alpha=215):
    cw, ch = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:ch, 0:cw]
    rx, ry = cw * 0.5 - radius, ch * 0.5 - radius
    dx = np.maximum(0.0, np.abs(xx - (cw - 1) * 0.5) - rx)
    dy = np.maximum(0.0, np.abs(yy - (ch - 1) * 0.5) - ry)
    dist = np.sqrt(dx * dx + dy * dy) - radius
    inside = np.clip(0.5 - dist, 0.0, 1.0)
    border = np.clip(1.0 - np.abs(dist + 1.0), 0.0, 1.0) * 0.65
    panel = np.zeros((ch, cw, 4), dtype=np.uint8)
    panel[..., 0] = np.clip(C_BG_DARK[0] * (1 - border) + C_GOLD[0] * border, 0, 255).astype(np.uint8)
    panel[..., 1] = np.clip(C_BG_DARK[1] * (1 - border) + C_GOLD[1] * border, 0, 255).astype(np.uint8)
    panel[..., 2] = np.clip(C_BG_DARK[2] * (1 - border) + C_GOLD[2] * border, 0, 255).astype(np.uint8)
    panel[..., 3] = np.clip(inside * alpha + border * 180, 0, 255).astype(np.uint8)
    return Image.fromarray(panel, "RGBA")


def make_bokeh_sprites(seed=2027, count=18):
    rng = np.random.default_rng(seed)
    particles = []
    for _ in range(count):
        r = int(round(rng.uniform(14, 34)))
        sz = r * 2 + 1
        yy, xx = np.mgrid[0:sz, 0:sz]
        d2 = ((xx - r) ** 2 + (yy - r) ** 2) / float((r * 0.45) ** 2)
        rgba = np.zeros((sz, sz, 4), dtype=np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = 250, 224, 148
        rgba[..., 3] = np.clip(np.exp(-d2 * 1.5) * rng.uniform(20, 48), 0, 64).astype(np.uint8)
        particles.append({
            "x0": rng.uniform(0.05, 0.95),
            "y0": rng.uniform(0.05, 0.95),
            "vx": rng.uniform(-0.004, 0.006),
            "vy": rng.uniform(-0.012, -0.004),
            "r": r,
            "sprite": Image.fromarray(rgba, "RGBA"),
        })
    return particles


def window_envelope(t, t_in, t_out, fade_in=0.55, fade_out=0.50):
    if t < t_in or t > t_out:
        return 0.0, 0.0
    a_in = ease_out_cubic((t - t_in) / fade_in) if t - t_in < fade_in else 1.0
    a_out = ease_out_cubic((t_out - t) / fade_out) if t_out - t < fade_out else 1.0
    return min(a_in, a_out), ease_out_cubic((t - t_in) / fade_in)


def paste_alpha(dst_rgba, sprite_rgba, x, y, alpha, dy=0):
    if alpha <= 0.01:
        return
    if alpha < 0.995:
        s = sprite_rgba.copy()
        s.putalpha(s.getchannel("A").point(lambda v: int(v * alpha)))
    else:
        s = sprite_rgba
    dst_rgba.alpha_composite(s, (int(round(x)), int(round(y + dy))))


def draw_gold_bar(dst_rgba, x, y, w_full, h_bar, alpha, prog_in):
    if alpha <= 0.01 or w_full <= 0:
        return
    cw = max(1, int(round(w_full * prog_in)))
    bar = Image.new("RGBA", (cw, h_bar), (*C_GOLD, int(255 * alpha)))
    dst_rgba.alpha_composite(bar, (int(round(x)), int(round(y))))


def build_blurred_bg(src_img, out_w, out_h, darken=0.35):
    mode = "width" if (src_img.width / src_img.height) < (out_w / out_h) else "height"
    im = sample_camera_crop(src_img, out_w, out_h, 0.5, 0.5, 1.0, mode=mode)
    im = im.filter(ImageFilter.GaussianBlur(radius=32))
    arr = (np.asarray(im, dtype=np.float32) * darken)
    arr[..., 0] = np.clip(arr[..., 0] * 0.80 + 4, 0, 255)
    arr[..., 1] = np.clip(arr[..., 1] * 0.92 + 12, 0, 255)
    arr[..., 2] = np.clip(arr[..., 2] * 0.85 + 8, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def make_pill(sprite, pad_x=34, pad_y=12, radius=32, fill=(*C_GOLD_BRIGHT, 245)):
    w, h = sprite.width + 2 * pad_x, sprite.height + 2 * pad_y
    yy, xx = np.mgrid[0:h, 0:w]
    rx, ry = w * 0.5 - radius, h * 0.5 - radius
    dx = np.maximum(0.0, np.abs(xx - (w - 1) * 0.5) - rx)
    dy = np.maximum(0.0, np.abs(yy - (h - 1) * 0.5) - ry)
    cov = np.clip(0.5 - (np.sqrt(dx * dx + dy * dy) - radius), 0.0, 1.0)
    pill = np.zeros((h, w, 4), dtype=np.uint8)
    pill[..., 0], pill[..., 1], pill[..., 2] = fill[0], fill[1], fill[2]
    pill[..., 3] = (cov * fill[3]).astype(np.uint8)
    img = Image.fromarray(pill, "RGBA")
    img.alpha_composite(sprite, (pad_x, pad_y))
    return img


def prepare_overlays(tr, is_vertical):
    ov = {}
    if not is_vertical:
        ov["s1_line"] = tr.render_line("প্রতিটি স্বপ্নের একটি সুন্দর শুরু আছে...", "bn_semibold", 44, C_IVORY)
        ov["s2_eye"] = tr.render_line("ADMISSION CAMPAIGN 2027", "sans_bold", 20, C_GOLD_BRIGHT, tracking=3.5)
        ov["s2_en"] = tr.render_line("DARUNNAZAT MODEL SCHOOL AND COLLEGE", "serif_bold", 50, C_IVORY, tracking=1.8)
        ov["s2_bn"] = tr.render_line("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 32, C_GOLD)
        ov["s3_eye"] = tr.render_line("MODERN QUALITY EDUCATION", "sans_bold", 17, C_GOLD_BRIGHT, tracking=3.0)
        ov["s3_main"] = tr.render_line("আধুনিক ও মানসম্পন্ন শিক্ষা", "bn_bold", 44, C_IVORY)
        ov["s3_p1"] = tr.render_line("জ্ঞান", "bn_bold", 40, C_GOLD_BRIGHT)
        ov["s3_dot"] = tr.render_line("•", "sans_bold", 34, C_GOLD)
        ov["s3_p2"] = tr.render_line("চিন্তাশক্তি", "bn_bold", 40, C_IVORY)
        ov["s3_p3"] = tr.render_line("সৃজনশীলতা", "bn_bold", 40, C_GOLD_BRIGHT)
        ov["s4_eye"] = tr.render_line("ISLAMIC & MORAL VALUES", "sans_bold", 17, C_GOLD_BRIGHT, tracking=3.0)
        ov["s4_main"] = tr.render_line("ইসলামী আদর্শ ও নৈতিক মূল্যবোধ", "bn_bold", 44, C_IVORY)
        ov["s4_sub"] = tr.render_line("নৈতিকতা   |   শিষ্টাচার   |   মানবিক মূল্যবোধ", "bn_semibold", 34, C_GOLD_BRIGHT)
        ov["s5a_eye"] = tr.render_line("STUDENT ACHIEVEMENT", "sans_bold", 16, C_GOLD_BRIGHT, tracking=3.0)
        ov["s5a_main"] = tr.render_line("প্রতিভার বিকাশ", "bn_bold", 44, C_IVORY)
        ov["s5b_eye"] = tr.render_line("CREATIVITY & CONFIDENCE", "sans_bold", 16, C_GOLD_BRIGHT, tracking=3.0)
        ov["s5b_main"] = tr.render_line("আত্মবিশ্বাস ও সৃজনশীলতা", "bn_bold", 44, C_IVORY)
        ov["s5c_eye"] = tr.render_line("JOYFUL LEARNING", "sans_bold", 16, C_GOLD_BRIGHT, tracking=3.0)
        ov["s5c_main"] = tr.render_line("আনন্দময় শিক্ষাজীবন", "bn_bold", 44, C_IVORY)
        ov["s6a_badge"] = tr.render_line("ভর্তি চলছে  •  ২০২৭ শিক্ষাবর্ষ", "bn_bold", 34, C_BG_DARK, shadow=False)
        ov["s6a_sub"] = tr.render_line("আপনার সন্তানের সুন্দর আগামী গড়ার যাত্রায় আমাদের সঙ্গে থাকুন", "bn_semibold", 30, C_IVORY)
        ov["s6_badge"] = tr.render_line("ভর্তি চলছে  —  ২০২৭ শিক্ষাবর্ষ", "bn_bold", 30, C_BG_DARK, shadow=False)
        ov["s6_en"] = tr.render_line("DARUNNAZAT MODEL SCHOOL AND COLLEGE", "serif_bold", 54, C_IVORY, tracking=2.0)
        ov["s6_bn"] = tr.render_line("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 34, C_GOLD_BRIGHT)
        ov["s6_addr"] = tr.render_line("ঠিকানা: [প্রতিষ্ঠানের ঠিকানা]", "bn_medium", 27, C_MINT_SOFT)
        ov["s6_phone"] = tr.render_line("যোগাযোগ: [অফিশিয়াল মোবাইল নম্বর]", "bn_medium", 27, C_MINT_SOFT)
        ov["s6_tag"] = tr.render_line("“আধুনিক শিক্ষায় আলোকিত, ইসলামী আদর্শে সমৃদ্ধ।”", "bn_bold", 38, C_GOLD_BRIGHT)
    else:
        ov["s1_line1"] = tr.render_line("প্রতিটি স্বপ্নের একটি", "bn_semibold", 48, C_IVORY)
        ov["s1_line2"] = tr.render_line("সুন্দর শুরু আছে...", "bn_bold", 50, C_GOLD_BRIGHT)
        ov["s2_eye"] = tr.render_line("ADMISSION CAMPAIGN 2027", "sans_bold", 22, C_GOLD_BRIGHT, tracking=3.0)
        ov["s2_en1"] = tr.render_line("DARUNNAZAT MODEL", "serif_bold", 48, C_IVORY, tracking=1.6)
        ov["s2_en2"] = tr.render_line("SCHOOL AND COLLEGE", "serif_bold", 46, C_IVORY, tracking=1.6)
        ov["s2_bn"] = tr.render_line("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 34, C_GOLD)
        ov["s3_eye"] = tr.render_line("MODERN QUALITY EDUCATION", "sans_bold", 20, C_GOLD_BRIGHT, tracking=2.8)
        ov["s3_main"] = tr.render_line("আধুনিক ও মানসম্পন্ন শিক্ষা", "bn_bold", 48, C_IVORY)
        ov["s3_p1"] = tr.render_line("জ্ঞান", "bn_bold", 42, C_GOLD_BRIGHT)
        ov["s3_dot"] = tr.render_line("•", "sans_bold", 34, C_GOLD)
        ov["s3_p2"] = tr.render_line("চিন্তাশক্তি", "bn_bold", 42, C_IVORY)
        ov["s3_p3"] = tr.render_line("সৃজনশীলতা", "bn_bold", 42, C_GOLD_BRIGHT)
        ov["s4_eye"] = tr.render_line("ISLAMIC & MORAL VALUES", "sans_bold", 20, C_GOLD_BRIGHT, tracking=2.8)
        ov["s4_main"] = tr.render_line("ইসলামী আদর্শ ও নৈতিক মূল্যবোধ", "bn_bold", 46, C_IVORY)
        ov["s4_sub"] = tr.render_line("নৈতিকতা  |  শিষ্টাচার  |  মানবিক মূল্যবোধ", "bn_semibold", 34, C_GOLD_BRIGHT)
        ov["s5a_eye"] = tr.render_line("STUDENT ACHIEVEMENT", "sans_bold", 20, C_GOLD_BRIGHT, tracking=2.8)
        ov["s5a_main"] = tr.render_line("প্রতিভার বিকাশ ও অর্জন", "bn_bold", 46, C_IVORY)
        ov["s5b_eye"] = tr.render_line("CREATIVITY & CONFIDENCE", "sans_bold", 20, C_GOLD_BRIGHT, tracking=2.8)
        ov["s5b_main"] = tr.render_line("আত্মবিশ্বাস ও সৃজনশীলতা", "bn_bold", 46, C_IVORY)
        ov["s5c_eye"] = tr.render_line("JOYFUL LEARNING", "sans_bold", 20, C_GOLD_BRIGHT, tracking=2.8)
        ov["s5c_main"] = tr.render_line("আনন্দময় শিক্ষাজীবন", "bn_bold", 46, C_IVORY)
        ov["s6a_badge"] = tr.render_line("ভর্তি চলছে  •  ২০২৭ শিক্ষাবর্ষ", "bn_bold", 34, C_BG_DARK, shadow=False)
        ov["s6a_sub1"] = tr.render_line("আপনার সন্তানের সুন্দর আগামী গড়ার যাত্রায়", "bn_semibold", 32, C_IVORY)
        ov["s6a_sub2"] = tr.render_line("আমাদের সঙ্গে থাকুন", "bn_semibold", 34, C_GOLD_BRIGHT)
        ov["s6_badge"] = tr.render_line("ভর্তি চলছে  —  ২০২৭ শিক্ষাবর্ষ", "bn_bold", 32, C_BG_DARK, shadow=False)
        ov["s6_en1"] = tr.render_line("DARUNNAZAT MODEL", "serif_bold", 46, C_IVORY, tracking=1.6)
        ov["s6_en2"] = tr.render_line("SCHOOL AND COLLEGE", "serif_bold", 44, C_IVORY, tracking=1.6)
        ov["s6_bn"] = tr.render_line("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 34, C_GOLD_BRIGHT)
        ov["s6_addr"] = tr.render_line("ঠিকানা: [প্রতিষ্ঠানের ঠিকানা]", "bn_medium", 29, C_MINT_SOFT)
        ov["s6_phone"] = tr.render_line("যোগাযোগ: [অফিশিয়াল মোবাইল নম্বর]", "bn_medium", 29, C_MINT_SOFT)
        ov["s6_tag1"] = tr.render_line("“আধুনিক শিক্ষায় আলোকিত,", "bn_bold", 38, C_GOLD_BRIGHT)
        ov["s6_tag2"] = tr.render_line("ইসলামী আদর্শে সমৃদ্ধ।”", "bn_bold", 38, C_GOLD_BRIGHT)
    return ov


class VideoCompositor:
    def __init__(self, photos, tr, is_vertical=False):
        self.photos = photos
        self.is_vertical = is_vertical
        self.w, self.h = (1080, 1920) if is_vertical else (1920, 1080)
        self.ov = prepare_overlays(tr, is_vertical)
        self.ov["pill_s6a"] = make_pill(self.ov["s6a_badge"], pad_x=38, pad_y=14, radius=30)
        self.ov["pill_s6"] = make_pill(self.ov["s6_badge"], pad_x=40, pad_y=14, radius=30)
        self.vig = create_vignette_mask(self.w, self.h, strength=0.22)
        self.scrim_low = create_bottom_scrim(self.w, self.h, int(self.h * (0.60 if is_vertical else 0.56)), max_alpha=0.92)
        if not is_vertical:
            self.s2_card = create_emerald_card_backdrop(360, 804, 1560, 1020, radius=22, alpha=210)
            self.s6_border = create_emerald_card_backdrop(120, 88, 1800, 992, radius=28, alpha=35)
        else:
            self.s2_card = create_emerald_card_backdrop(54, 1335, 1026, 1735, radius=24, alpha=220)
            self.bg_6 = build_blurred_bg(photos["6.jpeg"], self.w, self.h, darken=0.26)
            self.bg_8 = build_blurred_bg(photos["8.jpeg"], self.w, self.h, darken=0.28)
            self.bg_7 = build_blurred_bg(photos["7.jpeg"], self.w, self.h, darken=0.28)
        self.particles = make_bokeh_sprites(seed=2027, count=18)
        self.shots = [
            ("1",  "1.jpeg",  0.00,  7.00, 0.85),
            ("2",  "6.jpeg",  7.00, 15.80, 0.85),
            ("3a", "4.jpeg", 15.80, 20.80, 0.65),
            ("3b", "4.jpeg", 20.80, 27.00, 0.85),
            ("4",  "2.jpeg", 27.00, 36.40, 0.85),
            ("5a", "8.jpeg", 36.40, 40.10, 0.60),
            ("5b", "7.jpeg", 40.10, 43.50, 0.60),
            ("5c", "3.jpeg", 43.50, 46.60, 0.85),
            ("6",  "10.jpeg",46.60, 62.00, 0.00),
        ]

    def render_shot(self, shot_id, t):
        s_info = [s for s in self.shots if s[0] == shot_id][0]
        _, img_key, t0, t1, _ = s_info
        pad = 0.45
        eu = ease_in_out(np.clip((t - (t0 - pad)) / ((t1 + pad) - (t0 - pad)), 0.0, 1.0))
        src = self.photos[img_key]

        if not self.is_vertical:
            if shot_id == "1":
                return sample_camera_crop(src, self.w, self.h, 0.50 + 0.02 * eu, 0.48 + 0.01 * eu, 1.00 - 0.16 * eu, "width")
            elif shot_id == "2":
                return sample_camera_crop(src, self.w, self.h, 0.50, 0.470 + 0.085 * eu, 1.00, "width")
            elif shot_id == "3a":
                return sample_camera_crop(src, self.w, self.h, 0.50, 0.515 + 0.030 * eu, 1.00 - 0.14 * eu, "width")
            elif shot_id == "3b":
                return sample_camera_crop(src, self.w, self.h, 0.64 - 0.28 * eu, 0.60 + 0.01 * eu, 0.72, "width")
            elif shot_id == "4":
                return sample_camera_crop(src, self.w, self.h, 0.50 + 0.01 * eu, 0.275 + 0.045 * eu, 1.00 - 0.05 * eu, "width")
            elif shot_id == "5a":
                return sample_camera_crop(src, self.w, self.h, 0.50, 0.57 - 0.02 * eu, 1.00 - 0.15 * eu, "width")
            elif shot_id == "5b":
                return sample_camera_crop(src, self.w, self.h, 0.425 + 0.025 * eu, 0.56 - 0.01 * eu, 0.84, "width")
            elif shot_id == "5c":
                return sample_camera_crop(src, self.w, self.h, 0.50, 0.365 - 0.045 * eu, 1.00, "width")
            elif shot_id == "6":
                return sample_camera_crop(src, self.w, self.h, 0.53 - 0.03 * eu, 0.63 - 0.01 * eu, 0.88 + 0.12 * eu, "width")
        else:
            if shot_id == "1":
                return sample_camera_crop(src, self.w, self.h, 0.51 + 0.02 * eu, 0.50 - 0.02 * eu, 1.00 - 0.12 * eu, "height")
            elif shot_id == "2":
                return make_framed_vertical_shot(src, self.bg_6, self.w, self.h, eu, 1.0, 1.7, win_y=180, win_h=1050, src_crop=(0.0, 0.08, 1.0, 0.88))
            elif shot_id == "3a":
                return sample_camera_crop(src, self.w, self.h, 0.76 - 0.08 * eu, 0.45, 0.88, "height")
            elif shot_id == "3b":
                return sample_camera_crop(src, self.w, self.h, 0.24 + 0.10 * eu, 0.45, 0.88, "height")
            elif shot_id == "4":
                return sample_camera_crop(src, self.w, self.h, 0.55, 0.49 - 0.05 * eu, 0.96 - 0.10 * eu, "height")
            elif shot_id == "5a":
                return make_framed_vertical_shot(src, self.bg_8, self.w, self.h, eu, 1.0, 1.8, win_y=450, win_h=780)
            elif shot_id == "5b":
                return make_framed_vertical_shot(src, self.bg_7, self.w, self.h, eu, 1.0, 1.6, win_y=470, win_h=700, src_crop=(0.0, 0.0, 0.86, 1.0))
            elif shot_id == "5c":
                return sample_camera_crop(src, self.w, self.h, 0.52, 0.50 - 0.04 * eu, 0.96 - 0.08 * eu, "height")
            elif shot_id == "6":
                fg = sample_camera_crop(src, self.w, 810, 0.53 - 0.03 * eu, 0.60, 0.88 + 0.12 * eu, "width")
                canvas = Image.new("RGB", (self.w, self.h), C_BG_DARK)
                canvas.paste(fg, (0, 85))
                arr = np.asarray(canvas, dtype=np.float32).copy()
                ys = np.arange(700, 905, dtype=np.float32)
                mix = ((ys - 700.0) / 205.0) ** 1.4
                arr[700:905] = arr[700:905] * (1.0 - mix[:, None, None]) + np.array(C_BG_DARK, dtype=np.float32)[None, None, :] * mix[:, None, None]
                ys_top = np.arange(85, 165, dtype=np.float32)
                mix_t = 1.0 - ((ys_top - 85.0) / 80.0)
                arr[85:165] = arr[85:165] * (1.0 - mix_t[:, None, None]) + np.array(C_BG_DARK, dtype=np.float32)[None, None, :] * mix_t[:, None, None]
                return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

    def compose_frame(self, frame_idx):
        t = frame_idx / float(FPS)
        base_img = None
        for idx, (sid, _, t0, t1, tdur) in enumerate(self.shots):
            if t0 <= t < t1 or (idx == len(self.shots) - 1 and t >= t0):
                base_img = self.render_shot(sid, t)
                if tdur > 0 and idx + 1 < len(self.shots) and t >= (t1 - tdur):
                    next_img = self.render_shot(self.shots[idx + 1][0], t)
                    base_img = Image.blend(base_img, next_img, ease_in_out((t - (t1 - tdur)) / tdur))
                break

        rgba = base_img.convert("RGBA")
        rgba.alpha_composite(self.vig, (0, 0))

        # Fast pre-baked warm bokeh motes
        for p in self.particles:
            px = int(((p["x0"] + p["vx"] * t) % 1.0) * self.w) - p["r"]
            py = int(((p["y0"] + p["vy"] * t) % 1.0) * self.h) - p["r"]
            if 0 <= px < self.w - 2 * p["r"] and 0 <= py < self.h - 2 * p["r"]:
                rgba.alpha_composite(p["sprite"], (px, py))

        if not self.is_vertical and t >= 51.0:
            veil_a = ease_out_cubic(min(1.0, (t - 51.0) / 1.1)) * 0.85
            if veil_a > 0.01:
                rgba.alpha_composite(Image.new("RGBA", (self.w, self.h), (*C_BG_DARK, int(255 * veil_a))), (0, 0))

        scrim_a = 0.0
        for a0, a1, max_sc in [(1.4, 6.6, 0.92), (8.6, 15.4, 0.85), (15.8, 26.6, 0.92), (27.0, 36.0, 0.92), (36.3, 46.2, 0.88), (46.7, 51.3, 0.90)]:
            env, _ = window_envelope(t, a0, a1, fade_in=0.5, fade_out=0.5)
            scrim_a = max(scrim_a, env * max_sc)
        if scrim_a > 0.01:
            sc = self.scrim_low.copy() if scrim_a < 0.99 else self.scrim_low
            if scrim_a < 0.99:
                sc.putalpha(sc.getchannel("A").point(lambda v: int(v * scrim_a)))
            rgba.alpha_composite(sc, (0, 0))

        ov = self.ov
        if not self.is_vertical:
            a, p = window_envelope(t, 1.6, 6.4)
            if a > 0:
                sp = ov["s1_line"]
                draw_gold_bar(rgba, (self.w - 180) // 2, 872, 180, 3, a, p)
                paste_alpha(rgba, sp, (self.w - sp.width) // 2, 892, a, dy=(1 - p) * 18)

            a, p = window_envelope(t, 8.8, 15.2, fade_in=0.7)
            if a > 0:
                paste_alpha(rgba, self.s2_card, 360, 804, a, dy=(1 - p) * 14)
                paste_alpha(rgba, ov["s2_eye"], (self.w - ov["s2_eye"].width) // 2, 824, a, dy=(1 - p) * 14)
                paste_alpha(rgba, ov["s2_en"], (self.w - ov["s2_en"].width) // 2, 860, a, dy=(1 - p) * 18)
                draw_gold_bar(rgba, (self.w - 340) // 2, 932, 340, 2, a, p)
                paste_alpha(rgba, ov["s2_bn"], (self.w - ov["s2_bn"].width) // 2, 948, a, dy=(1 - p) * 16)

            a, p = window_envelope(t, 16.2, 20.5)
            if a > 0:
                draw_gold_bar(rgba, 96, 868, 5, int(92 * p), a, 1.0)
                paste_alpha(rgba, ov["s3_eye"], 120, 864, a, dy=(1 - p) * 14)
                paste_alpha(rgba, ov["s3_main"], 120, 898, a, dy=(1 - p) * 18)

            a_grp, _ = window_envelope(t, 20.9, 26.3, fade_in=0.45, fade_out=0.55)
            if a_grp > 0:
                p1, p2, p3, dot = ov["s3_p1"], ov["s3_p2"], ov["s3_p3"], ov["s3_dot"]
                gap = 36
                cx0 = (self.w - (p1.width + dot.width + p2.width + dot.width + p3.width + gap * 4)) // 2
                a1, pr1 = window_envelope(t, 20.9, 26.3, 0.45, 0.55)
                a2, pr2 = window_envelope(t, 21.6, 26.3, 0.45, 0.55)
                a3, pr3 = window_envelope(t, 22.4, 26.3, 0.45, 0.55)
                paste_alpha(rgba, p1, cx0, 898, a1, dy=(1 - pr1) * 16)
                cx = cx0 + p1.width + gap
                paste_alpha(rgba, dot, cx, 902, a2)
                cx += dot.width + gap
                paste_alpha(rgba, p2, cx, 898, a2, dy=(1 - pr2) * 16)
                cx += p2.width + gap
                paste_alpha(rgba, dot, cx, 902, a3)
                cx += dot.width + gap
                paste_alpha(rgba, p3, cx, 898, a3, dy=(1 - pr3) * 16)

            a, p = window_envelope(t, 27.3, 31.3)
            if a > 0:
                draw_gold_bar(rgba, 96, 868, 5, int(92 * p), a, 1.0)
                paste_alpha(rgba, ov["s4_eye"], 120, 864, a, dy=(1 - p) * 14)
                paste_alpha(rgba, ov["s4_main"], 120, 898, a, dy=(1 - p) * 18)

            a, p = window_envelope(t, 31.5, 35.8)
            if a > 0:
                draw_gold_bar(rgba, (self.w - 220) // 2, 876, 220, 2, a, p)
                paste_alpha(rgba, ov["s4_sub"], (self.w - ov["s4_sub"].width) // 2, 898, a, dy=(1 - p) * 16)

            for t0, t1, ek, mk in [(36.7, 39.8, "s5a_eye", "s5a_main"), (40.3, 43.2, "s5b_eye", "s5b_main"), (43.7, 46.2, "s5c_eye", "s5c_main")]:
                a, p = window_envelope(t, t0, t1, fade_in=0.40, fade_out=0.40)
                if a > 0:
                    draw_gold_bar(rgba, 96, 868, 5, int(92 * p), a, 1.0)
                    paste_alpha(rgba, ov[ek], 120, 864, a, dy=(1 - p) * 14)
                    paste_alpha(rgba, ov[mk], 120, 898, a, dy=(1 - p) * 18)

            a, p = window_envelope(t, 46.9, 51.2, fade_in=0.5, fade_out=0.45)
            if a > 0:
                paste_alpha(rgba, ov["pill_s6a"], (self.w - ov["pill_s6a"].width) // 2, 822, a, dy=(1 - p) * 18)
                paste_alpha(rgba, ov["s6a_sub"], (self.w - ov["s6a_sub"].width) // 2, 916, a, dy=(1 - p) * 16)

            a_card, p_card = window_envelope(t, 51.5, 62.0, fade_in=0.75, fade_out=0.05)
            if a_card > 0:
                paste_alpha(rgba, self.s6_border, 120, 88, a_card, dy=0)
                paste_alpha(rgba, ov["pill_s6"], (self.w - ov["pill_s6"].width) // 2, 155, a_card, dy=(1 - p_card) * 16)
                paste_alpha(rgba, ov["s6_en"], (self.w - ov["s6_en"].width) // 2, 285, a_card, dy=(1 - p_card) * 20)
                paste_alpha(rgba, ov["s6_bn"], (self.w - ov["s6_bn"].width) // 2, 376, a_card, dy=(1 - p_card) * 18)
                draw_gold_bar(rgba, (self.w - 420) // 2, 462, 420, 2, a_card, p_card)
                a_ct, p_ct = window_envelope(t, 52.3, 62.0, fade_in=0.65, fade_out=0.05)
                if a_ct > 0:
                    paste_alpha(rgba, ov["s6_addr"], (self.w - ov["s6_addr"].width) // 2, 510, a_ct, dy=(1 - p_ct) * 16)
                    paste_alpha(rgba, ov["s6_phone"], (self.w - ov["s6_phone"].width) // 2, 572, a_ct, dy=(1 - p_ct) * 16)
                a_tg, p_tg = window_envelope(t, 55.8, 62.0, fade_in=0.80, fade_out=0.05)
                if a_tg > 0:
                    draw_gold_bar(rgba, (self.w - 280) // 2, 685, 280, 2, a_tg, p_tg)
                    paste_alpha(rgba, ov["s6_tag"], (self.w - ov["s6_tag"].width) // 2, 725, a_tg, dy=(1 - p_tg) * 18)
        else:
            a, p = window_envelope(t, 1.6, 6.4)
            if a > 0:
                draw_gold_bar(rgba, (self.w - 180) // 2, 1455, 180, 3, a, p)
                paste_alpha(rgba, ov["s1_line1"], (self.w - ov["s1_line1"].width) // 2, 1485, a, dy=(1 - p) * 18)
                paste_alpha(rgba, ov["s1_line2"], (self.w - ov["s1_line2"].width) // 2, 1560, a, dy=(1 - p) * 18)

            a, p = window_envelope(t, 8.8, 15.2, fade_in=0.7)
            if a > 0:
                paste_alpha(rgba, self.s2_card, 54, 1335, a, dy=(1 - p) * 14)
                paste_alpha(rgba, ov["s2_eye"], (self.w - ov["s2_eye"].width) // 2, 1370, a, dy=(1 - p) * 14)
                paste_alpha(rgba, ov["s2_en1"], (self.w - ov["s2_en1"].width) // 2, 1420, a, dy=(1 - p) * 18)
                paste_alpha(rgba, ov["s2_en2"], (self.w - ov["s2_en2"].width) // 2, 1485, a, dy=(1 - p) * 18)
                draw_gold_bar(rgba, (self.w - 300) // 2, 1568, 300, 2, a, p)
                paste_alpha(rgba, ov["s2_bn"], (self.w - ov["s2_bn"].width) // 2, 1592, a, dy=(1 - p) * 16)

            a, p = window_envelope(t, 16.2, 20.5)
            if a > 0:
                paste_alpha(rgba, ov["s3_eye"], (self.w - ov["s3_eye"].width) // 2, 1450, a, dy=(1 - p) * 14)
                draw_gold_bar(rgba, (self.w - 180) // 2, 1495, 180, 3, a, p)
                paste_alpha(rgba, ov["s3_main"], (self.w - ov["s3_main"].width) // 2, 1522, a, dy=(1 - p) * 18)

            a_grp, _ = window_envelope(t, 20.9, 26.3, fade_in=0.45, fade_out=0.55)
            if a_grp > 0:
                p1, p2, p3, dot = ov["s3_p1"], ov["s3_p2"], ov["s3_p3"], ov["s3_dot"]
                gap = 22
                cx0 = (self.w - (p1.width + dot.width + p2.width + dot.width + p3.width + gap * 4)) // 2
                a1, pr1 = window_envelope(t, 20.9, 26.3, 0.45, 0.55)
                a2, pr2 = window_envelope(t, 21.6, 26.3, 0.45, 0.55)
                a3, pr3 = window_envelope(t, 22.4, 26.3, 0.45, 0.55)
                paste_alpha(rgba, p1, cx0, 1510, a1, dy=(1 - pr1) * 16)
                cx = cx0 + p1.width + gap
                paste_alpha(rgba, dot, cx, 1515, a2)
                cx += dot.width + gap
                paste_alpha(rgba, p2, cx, 1510, a2, dy=(1 - pr2) * 16)
                cx += p2.width + gap
                paste_alpha(rgba, dot, cx, 1515, a3)
                cx += dot.width + gap
                paste_alpha(rgba, p3, cx, 1510, a3, dy=(1 - pr3) * 16)

            a, p = window_envelope(t, 27.3, 31.3)
            if a > 0:
                paste_alpha(rgba, ov["s4_eye"], (self.w - ov["s4_eye"].width) // 2, 1450, a, dy=(1 - p) * 14)
                draw_gold_bar(rgba, (self.w - 180) // 2, 1495, 180, 3, a, p)
                paste_alpha(rgba, ov["s4_main"], (self.w - ov["s4_main"].width) // 2, 1522, a, dy=(1 - p) * 18)

            a, p = window_envelope(t, 31.5, 35.8)
            if a > 0:
                draw_gold_bar(rgba, (self.w - 220) // 2, 1490, 220, 2, a, p)
                paste_alpha(rgba, ov["s4_sub"], (self.w - ov["s4_sub"].width) // 2, 1520, a, dy=(1 - p) * 16)

            for t0, t1, ek, mk, ty in [(36.7, 39.8, "s5a_eye", "s5a_main", 1315), (40.3, 43.2, "s5b_eye", "s5b_main", 1275), (43.7, 46.2, "s5c_eye", "s5c_main", 1480)]:
                a, p = window_envelope(t, t0, t1, fade_in=0.40, fade_out=0.40)
                if a > 0:
                    paste_alpha(rgba, ov[ek], (self.w - ov[ek].width) // 2, ty, a, dy=(1 - p) * 14)
                    draw_gold_bar(rgba, (self.w - 160) // 2, ty + 46, 160, 3, a, p)
                    paste_alpha(rgba, ov[mk], (self.w - ov[mk].width) // 2, ty + 70, a, dy=(1 - p) * 18)

            a, p = window_envelope(t, 46.9, 51.2, fade_in=0.5, fade_out=0.45)
            if a > 0:
                paste_alpha(rgba, ov["pill_s6a"], (self.w - ov["pill_s6a"].width) // 2, 1080, a, dy=(1 - p) * 18)
                paste_alpha(rgba, ov["s6a_sub1"], (self.w - ov["s6a_sub1"].width) // 2, 1210, a, dy=(1 - p) * 16)
                paste_alpha(rgba, ov["s6a_sub2"], (self.w - ov["s6a_sub2"].width) // 2, 1272, a, dy=(1 - p) * 16)

            a_card, p_card = window_envelope(t, 51.5, 62.0, fade_in=0.75, fade_out=0.05)
            if a_card > 0:
                paste_alpha(rgba, ov["pill_s6"], (self.w - ov["pill_s6"].width) // 2, 920, a_card, dy=(1 - p_card) * 16)
                paste_alpha(rgba, ov["s6_en1"], (self.w - ov["s6_en1"].width) // 2, 1045, a_card, dy=(1 - p_card) * 18)
                paste_alpha(rgba, ov["s6_en2"], (self.w - ov["s6_en2"].width) // 2, 1110, a_card, dy=(1 - p_card) * 18)
                paste_alpha(rgba, ov["s6_bn"], (self.w - ov["s6_bn"].width) // 2, 1192, a_card, dy=(1 - p_card) * 16)
                draw_gold_bar(rgba, (self.w - 360) // 2, 1265, 360, 2, a_card, p_card)
                a_ct, p_ct = window_envelope(t, 52.3, 62.0, fade_in=0.65, fade_out=0.05)
                if a_ct > 0:
                    paste_alpha(rgba, ov["s6_addr"], (self.w - ov["s6_addr"].width) // 2, 1305, a_ct, dy=(1 - p_ct) * 16)
                    paste_alpha(rgba, ov["s6_phone"], (self.w - ov["s6_phone"].width) // 2, 1368, a_ct, dy=(1 - p_ct) * 16)
                a_tg, p_tg = window_envelope(t, 55.8, 62.0, fade_in=0.80, fade_out=0.05)
                if a_tg > 0:
                    draw_gold_bar(rgba, (self.w - 220) // 2, 1480, 220, 2, a_tg, p_tg)
                    paste_alpha(rgba, ov["s6_tag1"], (self.w - ov["s6_tag1"].width) // 2, 1525, a_tg, dy=(1 - p_tg) * 18)
                    paste_alpha(rgba, ov["s6_tag2"], (self.w - ov["s6_tag2"].width) // 2, 1595, a_tg, dy=(1 - p_tg) * 18)

        rgb = rgba.convert("RGB")
        fade = 1.0
        if t < 1.0:
            fade = ease_in_out(t / 1.0)
        elif t > 60.8:
            fade = ease_in_out(max(0.0, (62.0 - t) / 1.2))
        if fade < 0.999:
            arr = np.asarray(rgb, dtype=np.float32)
            bg = np.array(C_BG_DARK, dtype=np.float32) * 0.65
            arr = bg + (arr - bg) * fade
            rgb = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        return rgb


def generate_thumbnail(photos, tr, out_path="thumbnail.jpg"):
    w, h = 1920, 1080
    src = photos["10.jpeg"]
    sw, sh = src.size
    crop_girls = src.crop((int(0.12 * sw), int(0.20 * sh), int(0.96 * sw), int(0.99 * sh)))
    rw = 1220
    fg = crop_girls.resize((rw, h), Image.Resampling.LANCZOS)
    canvas_rgb = Image.new("RGB", (w, h), (7, 26, 18))
    canvas_rgb.paste(fg, (w - rw, 0))
    arr = np.asarray(canvas_rgb, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)
    mask = np.clip(1.0 - (xs - 690.0) / 210.0, 0.0, 1.0) ** 1.3
    bg_col = np.array([7.0, 26.0, 18.0], dtype=np.float32)
    arr = arr * (1.0 - mask[None, :, None]) + bg_col[None, None, :] * mask[None, :, None]
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    canvas.alpha_composite(create_vignette_mask(w, h, strength=0.20), (0, 0))

    badge_txt = tr.render_line("ভর্তি চলছে  •  ২০২৭", "bn_bold", 32, C_BG_DARK, shadow=False)
    canvas.alpha_composite(make_pill(badge_txt, pad_x=32, pad_y=11, radius=26), (76, 160))
    canvas.alpha_composite(tr.render_line("আধুনিক শিক্ষায় আলোকিত,", "bn_bold", 50, C_IVORY), (76, 305))
    canvas.alpha_composite(tr.render_line("ইসলামী আদর্শে সমৃদ্ধ।", "bn_extrabold", 54, C_GOLD_BRIGHT), (76, 385))
    draw_gold_bar(canvas, 76, 505, 380, 4, 1.0, 1.0)
    canvas.alpha_composite(tr.render_line("DARUNNAZAT MODEL", "serif_bold", 48, C_IVORY, tracking=1.6), (76, 555))
    canvas.alpha_composite(tr.render_line("SCHOOL AND COLLEGE", "serif_bold", 46, C_IVORY, tracking=1.6), (76, 620))
    canvas.alpha_composite(tr.render_line("দারুননাজাত মডেল স্কুল অ্যান্ড কলেজ", "bn_semibold", 30, C_MINT_SOFT), (76, 712))
    canvas.alpha_composite(tr.render_line("ADMISSION CAMPAIGN 2027", "sans_bold", 20, C_GOLD, tracking=3.2), (76, 800))

    canvas.convert("RGB").save(out_path, quality=94)
    print(f"Saved thumbnail: {out_path}")


def encode_video(compositor, audio_path, out_path):
    cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{compositor.w}x{compositor.h}", "-r", str(FPS), "-i", "-",
        "-i", audio_path,
        "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.1",
        "-preset", "medium", "-crf", "20", "-maxrate", "3400k", "-bufsize", "6800k",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", "-shortest", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in range(TOTAL_FRAMES):
        proc.stdin.write(compositor.compose_frame(f).tobytes())
        if (f + 1) % 310 == 0 or f == TOTAL_FRAMES - 1:
            print(f"[{os.path.basename(out_path)}] Frame {f+1}/{TOTAL_FRAMES} ({100*(f+1)/TOTAL_FRAMES:.0f}%)", flush=True)
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed ({ret}): {err}")
    print(f"Encoded {out_path} successfully!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["master", "vertical", "both"], default="both")
    args = parser.parse_args()

    photos = load_graded_photos()
    tr = TextRenderer()
    generate_thumbnail(photos, tr, "thumbnail.jpg")

    audio_path = os.path.join(BUILD_DIR, "audio", "master_mix.wav")
    if args.only in ("master", "both"):
        encode_video(VideoCompositor(photos, tr, is_vertical=False), audio_path, "admission-campaign-2027-master.mp4")
    if args.only in ("vertical", "both"):
        encode_video(VideoCompositor(photos, tr, is_vertical=True), audio_path, "admission-campaign-2027-vertical.mp4")


if __name__ == "__main__":
    main()
