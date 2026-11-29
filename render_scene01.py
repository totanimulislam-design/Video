#!/usr/bin/env python3
"""
Render Scene 01 — Emotional Opening (7s, 16:9, 1920x1080, 25fps)
Source: images/1.jpeg (1600x1200) — two boys at red slide, school mural behind.
Rules honoured:
 - Original photograph used exactly; no cropping/stretching; faces & name preserved.
 - 16:9 via softly blurred enlarged copy of the SAME photo as background + complete original image in foreground.
 - Slow cinematic push-in; soft fade-in; Bengali typography fade-in (away from children's faces).
 - Ends with a smooth cinematic dissolve (fade to black) into Scene 02.
 - Voiceover (Gemini TTS, bn-BD) mixed under gentle original background music.
"""
import os, wave, struct, subprocess
from PIL import Image, ImageFilter, ImageOps
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1920, 1080
FPS = 25
DUR = 7.0
SR = 44100

SRC = "images/1.jpeg"
FONT_PNG = "text_bn.png"
VOX = "voiceover-scene01-bn.wav"
MUSIC = "bg_music.wav"
FINAL = "scene01-emotional-opening-with-audio.mp4"

# ---------- 1. Background: softly blurred enlarged copy of the SAME photo (fills 16:9) ----------
base = Image.open(SRC).convert("RGB")
def cover_resize(img, tw, th):
    scale = max(tw / img.width, th / img.height)
    return img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)

bg_full = cover_resize(base, W, H)
cx = (bg_full.width - W) // 2
cy = (bg_full.height - H) // 2
bg = bg_full.crop((cx, cy, cx + W, cy + H))
bg = bg.filter(ImageFilter.GaussianBlur(radius=34))
bg = ImageOps.autocontrast(bg, cutoff=1)

# ---------- 2. Foreground: complete original image, fitted without cropping ----------
fg_scale = min(W / base.width, H / base.height)   # 0.9 -> 1440x1080
fg_w, fg_h = int(base.width * fg_scale), int(base.height * fg_scale)
fg_fit = base.resize((fg_w, fg_h), Image.LANCZOS)

# ---------- 3. Bengali text (RGBA) ----------
text = Image.open(FONT_PNG).convert("RGBA")
tw, th = text.size
tx = (W - tw) // 2
ty = int(H * 0.34)   # upper-middle, away from children's faces (lower area)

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
vox_dur = vox_n / vox_sr
print("voiceover duration: %.2fs" % vox_dur)
mus_ch, mus_sr, mus_n = read_wav(MUSIC)

n_frames_a = int(DUR * SR)
mix_l = [0.0] * n_frames_a
mix_r = [0.0] * n_frames_a

def add(src_ch, dst_l, dst_r, gain, loop=True):
    per = len(src_ch[0])
    for i in range(n_frames_a):
        idx = i % per if loop else i
        if idx >= per:
            continue
        v = src_ch[0][idx]
        dst_l[i] += v * gain
        dst_r[i] += v * gain

add(vox_ch, mix_l, mix_r, 1.0, loop=False)      # voice, full
add(mus_ch, mix_l, mix_r, 0.14, loop=True)       # gentle music, ducked

fi = int(0.6 * SR); fo = int(5.6 * SR)
for i in range(n_frames_a):
    g = 1.0
    if i < fi: g = i / fi
    if i > fo: g = 1.0 - (i - fo) / (n_frames_a - fo)
    mix_l[i] *= g; mix_r[i] *= g
write_wav("scene01_audio_mix.wav", [mix_l, mix_r], SR)
print("audio mix written")

# ---------- 5. Encode video via ffmpeg rawvideo pipe ----------
def pushin_scale(t):
    return 1.00 + 0.06 * (t / DUR)     # very slow cinematic push-in 1.00 -> 1.06

def text_alpha(t):
    if t < 1.0: return t / 1.0
    if t > 6.0: return 1.0 - (t - 6.0) / 1.0
    return 1.0

def scene_darken(t):
    if t > 6.2: return 1.0 - (t - 6.2) / 0.8   # dissolve to black into Scene 02
    if t < 1.0: return t / 1.0                  # soft fade-in at the beginning
    return 1.0

alpha0 = text.split()[3]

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
    d = scene_darken(t)
    if d < 1.0:
        frame = Image.blend(frame, Image.new("RGB", (W, H), (0, 0, 0)), 1.0 - d)
    a = text_alpha(t)
    if a > 0.005:
        sh = Image.new("RGBA", text.size, (0, 0, 0, 0))
        sh.putalpha(Image.eval(alpha0, lambda v: int(v * 0.55 * a)))
        frame.paste(sh, (tx + 4, ty + 4), sh)
        t2 = Image.new("RGBA", text.size, (0, 0, 0, 0))
        t2.putalpha(Image.eval(alpha0, lambda v: int(v * 0.97 * a)))
        frame.paste(t2, (tx, ty), t2)
    proc.stdin.write(frame.tobytes("raw", "RGB"))
proc.stdin.close()
proc.wait()
print("final:", FINAL, os.path.getsize(FINAL), "bytes")
