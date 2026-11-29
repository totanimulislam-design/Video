#!/usr/bin/env python3
"""
Render Scene 01 — Emotional Opening (7s, 16:9, 1920x1080, 25fps)
Cinematic Edition:
 - Original photograph (images/1.jpeg) preserved without cropping/stretching faces.
 - Softly blurred 16:9 background + warm golden-hour color grade + radial vignette.
 - Subtle cinematic letterbox bars + eased slow push-in.
 - Properly shaped Bengali typography (text_bn.png) with soft shadow & fade.
 - New voiceover (voiceover-scene01-bn-v2.wav) mixed with gentle background music.
"""
import os, wave, struct, subprocess, math
from PIL import Image, ImageFilter, ImageOps, ImageEnhance, ImageDraw
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1920, 1080
FPS = 25
DUR = 7.0
SR = 44100

SRC = "images/1.jpeg"
FONT_PNG = "text_bn.png"
VOX = "voiceover-scene01-bn-v2.wav"
MUSIC = "bg_music.wav"
FINAL = "scene01-emotional-opening-with-audio.mp4"


def cinematic_grade(img):
    """Apply subtle warm golden-hour cinematic color grade."""
    img = ImageEnhance.Contrast(img).enhance(1.08)
    img = ImageEnhance.Color(img).enhance(1.06)
    r, g, b = img.split()
    r = r.point(lambda v: min(255, int(v * 1.04 + 3)))
    g = g.point(lambda v: min(255, int(v * 1.01 + 1)))
    b = b.point(lambda v: max(0, int(v * 0.94)))
    return Image.merge("RGB", (r, g, b))


def make_vignette(w, h, strength=0.45):
    """Create a radial vignette mask (L mode, 255=clear, lower=darker)."""
    vig = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(vig)
    cx, cy = w / 2.0, h / 2.0
    max_r = math.hypot(cx, cy)
    steps = 40
    for i in range(steps, 0, -1):
        frac = i / steps
        if frac < 0.55:
            continue
        t = (frac - 0.55) / 0.45
        val = int(255 * (1.0 - strength * (t ** 1.8)))
        rx = cx * frac * 1.15
        ry = cy * frac * 1.15
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=val)
    return vig.filter(ImageFilter.GaussianBlur(radius=60))


# ---------- 1. Background ----------
base = Image.open(SRC).convert("RGB")

def cover_resize(img, tw, th):
    scale = max(tw / img.width, th / img.height)
    return img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)

bg_full = cover_resize(base, W, H)
cx = (bg_full.width - W) // 2
cy = (bg_full.height - H) // 2
bg = bg_full.crop((cx, cy, cx + W, cy + H))
bg = bg.filter(ImageFilter.GaussianBlur(radius=38))
bg = ImageOps.autocontrast(bg, cutoff=1)
bg = ImageEnhance.Brightness(bg).enhance(0.72)
bg = cinematic_grade(bg)

# ---------- 2. Foreground ----------
fg_scale = min(W / base.width, H / base.height)
fg_w, fg_h = int(base.width * fg_scale), int(base.height * fg_scale)
fg_fit = cinematic_grade(base.resize((fg_w, fg_h), Image.LANCZOS))

vignette_mask = make_vignette(W, H, strength=0.42)
black_frame = Image.new("RGB", (W, H), (0, 0, 0))

# ---------- 3. Bengali text (RGBA) ----------
text = Image.open(FONT_PNG).convert("RGBA")
tw, th = text.size
tx = (W - tw) // 2
ty = int(H * 0.28)
alpha0 = text.split()[3]
text_glow = alpha0.filter(ImageFilter.GaussianBlur(radius=10))

# ---------- 4. Audio: voiceover + gentle music ----------
def read_wav(path):
    with wave.open(path, 'rb') as w:
        nch = w.getnchannels(); sw = w.getsampwidth(); sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    ch = []
    if sw == 2:
        hs = struct.unpack('<%dh' % (n * nch), raw)
        for c in range(nch):
            ch.append([hs[i] / 32768.0 for i in range(c, len(hs), nch)])
    elif sw == 1:
        bs = struct.unpack('<%dB' % (n * nch), raw)
        for c in range(nch):
            ch.append([(bs[i] - 128) / 128.0 for i in range(c, len(bs), nch)])
    return ch, sr, n

def resample_mono(samples, src_sr, dst_sr):
    if src_sr == dst_sr:
        return samples
    ratio = src_sr / dst_sr
    out_len = int(len(samples) / ratio)
    out = [0.0] * out_len
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        s0 = samples[idx]
        s1 = samples[idx + 1] if idx + 1 < len(samples) else s0
        out[i] = s0 + (s1 - s0) * frac
    return out

def write_wav(path, ch_lists, sr):
    n = len(ch_lists[0]); nch = len(ch_lists)
    with wave.open(path, 'wb') as w:
        w.setnchannels(nch); w.setsampwidth(2); w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            for c in range(nch):
                s = max(-1.0, min(1.0, ch_lists[c][i]))
                frames += struct.pack('<h', int(s * 32767))
        w.writeframes(bytes(frames))

vox_ch, vox_sr, vox_n = read_wav(VOX)
vox_mono = resample_mono(vox_ch[0], vox_sr, SR)
print(f"voiceover duration: {len(vox_mono)/SR:.2f}s (sr={vox_sr} -> {SR})")

mus_ch, mus_sr, mus_n = read_wav(MUSIC)
mus_mono = resample_mono(mus_ch[0], mus_sr, SR)

n_frames_a = int(DUR * SR)
mix_l = [0.0] * n_frames_a
mix_r = [0.0] * n_frames_a

# Delay voiceover by 0.6s for cinematic breathing room
vox_offset = int(0.6 * SR)
for i, v in enumerate(vox_mono):
    idx = i + vox_offset
    if idx < n_frames_a:
        mix_l[idx] += v * 1.0
        mix_r[idx] += v * 1.0

# Gentle background music, slightly ducked during voiceover
per = len(mus_mono)
for i in range(n_frames_a):
    v = mus_mono[i % per]
    in_vox = vox_offset <= i < (vox_offset + len(vox_mono))
    gain = 0.12 if in_vox else 0.18
    mix_l[i] += v * gain
    mix_r[i] += v * gain

fi = int(0.7 * SR); fo = int(5.7 * SR)
for i in range(n_frames_a):
    g = 1.0
    if i < fi: g = i / fi
    if i > fo: g = 1.0 - (i - fo) / (n_frames_a - fo)
    mix_l[i] *= g; mix_r[i] *= g

write_wav("scene01_audio_mix.wav", [mix_l, mix_r], SR)
print("audio mix written")

# ---------- 5. Encode video via ffmpeg rawvideo pipe ----------
def ease_in_out(u):
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, u)))

def pushin_scale(t):
    return 1.00 + 0.07 * ease_in_out(t / DUR)

def text_alpha(t):
    if t < 0.8: return 0.0
    if t < 1.8: return ease_in_out((t - 0.8) / 1.0)
    if t > 5.8: return ease_in_out(1.0 - (t - 5.8) / 1.0)
    return 1.0

def scene_darken(t):
    if t > 6.1: return 1.0 - (t - 6.1) / 0.9
    if t < 1.0: return t / 1.0
    return 1.0

BAR_H = 54  # Subtle cinematic letterbox bars

cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
    "-i", "-",
    "-i", "scene01_audio_mix.wav",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow",
    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
    FINAL]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

n_frames = int(DUR * FPS)
for i in range(n_frames):
    t = i / FPS
    frame = bg.copy()
    s = pushin_scale(t)
    fw2, fh2 = int(fg_w * s), int(fg_h * s)
    fg = fg_fit.resize((fw2, fh2), Image.LANCZOS)
    fx = (W - fw2) // 2
    fy = (H - fh2) // 2
    frame.paste(fg, (fx, fy))

    # Apply radial vignette
    frame = Image.composite(frame, black_frame, vignette_mask)

    # Cinematic letterbox bars
    draw = ImageDraw.Draw(frame)
    draw.rectangle([0, 0, W, BAR_H], fill=(0, 0, 0))
    draw.rectangle([0, H - BAR_H, W, H], fill=(0, 0, 0))

    # Fade in / fade out
    d = scene_darken(t)
    if d < 1.0:
        frame = Image.blend(frame, black_frame, 1.0 - d)

    # Bengali typography with soft dark glow
    a = text_alpha(t)
    if a > 0.005:
        sh = Image.new("RGBA", text.size, (0, 0, 0, 0))
        sh.putalpha(Image.eval(text_glow, lambda v: int(v * 0.75 * a)))
        frame.paste(sh, (tx, ty + 3), sh)
        t2 = Image.new("RGBA", text.size, (255, 250, 240, 0))
        t2.putalpha(Image.eval(alpha0, lambda v: int(v * 0.98 * a)))
        frame.paste(t2, (tx, ty), t2)

    proc.stdin.write(frame.tobytes("raw", "RGB"))

proc.stdin.close()
proc.wait()
print("final:", FINAL, os.path.getsize(FINAL), "bytes")
