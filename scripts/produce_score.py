"""
Voice of Dhaka — cinematic score & sound design for the Darunnazat film.

A 62-second piece in D minor, built from:
  * felt piano motif (Dm – Bb – F – Csus4 – Gm – A7)
  * dark analogue pad bed with slow filter motion
  * low strings / cello swell entering at the institution chapter
  * sub drops on chapter cuts, projector clicks, paper rustles, risers,
    heartbeat under the achievement beat, tape-stop into the end card

Outputs
  /tmp/video_build/mix/master_mix.wav   (VO + music + SFX, -14 LUFS)
  /tmp/video_build/mix/music_stem.wav   (score + SFX only)
  /tmp/video_build/mix/sfx_stem.wav

Run:  python scripts/produce_score.py
"""
import os
import subprocess
import wave

import numpy as np
from scipy.signal import butter, sosfiltfilt, fftconvolve

SR = 48000
DUR = 62.0
N = int(SR * DUR)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUILD = os.environ.get("VIDEO_BUILD_DIR", "/tmp/video_build")
MIXDIR = os.path.join(BUILD, "mix")

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

rng = np.random.default_rng(2027)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def place(buf, sig, t, gain=1.0, pan=0.0):
    """Add a mono signal into a stereo buffer at time t with constant-power pan."""
    s0 = int(t * SR)
    if s0 >= buf.shape[1]:
        return
    s1 = min(buf.shape[1], s0 + len(sig))
    if s1 <= s0:
        return
    a = (pan + 1) * 0.25 * np.pi
    buf[0, s0:s1] += sig[: s1 - s0] * gain * np.cos(a)
    buf[1, s0:s1] += sig[: s1 - s0] * gain * np.sin(a)


def env_adsr(n, att, dec, sus, rel, sr=SR):
    a = max(1, int(att * sr))
    d = max(1, int(dec * sr))
    r = max(1, int(rel * sr))
    e = np.ones(n, np.float32) * sus
    a = min(a, n)
    e[:a] = np.linspace(0, 1, a) ** 0.7
    dd = min(d, n - a)
    if dd > 0:
        e[a:a + dd] = 1 - (1 - sus) * (np.linspace(0, 1, dd) ** 1.4)
    if r < n:
        e[-r:] *= np.linspace(1, 0, r) ** 1.2
    return e


def lp(x, fc, order=2):
    return sosfiltfilt(butter(order, min(fc, SR * 0.45), btype="low", fs=SR, output="sos"), x)


def hp(x, fc, order=2):
    return sosfiltfilt(butter(order, max(fc, 20), btype="high", fs=SR, output="sos"), x)


def bp(x, f1, f2, order=2):
    return sosfiltfilt(butter(order, [max(f1, 20), min(f2, SR * 0.45)], btype="band",
                             fs=SR, output="sos"), x)


# ---------------------------------------------------------------------------
# instruments
# ---------------------------------------------------------------------------
def felt_piano(midi, dur=2.4, vel=0.5, bright=0.4):
    dur = float(dur)
    n = int((dur + 2.6) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = hz(midi)
    sig = np.zeros(n, np.float32)
    nh = min(9, int(9000 / max(f, 40)))
    for k in range(1, nh + 1):
        fk = f * k * np.sqrt(1 + 0.00018 * k * k)
        amp = 1.0 / (k ** (1.6 + (1 - bright) * 1.1))
        tau = (3.4 / (1 + 0.42 * (k - 1))) * (0.6 + 0.7 * (55.0 / max(midi, 36)))
        env = np.exp(-t / max(tau, 0.15))
        sig += amp * env * np.sin(2 * np.pi * fk * t + 0.6 * k)
        if k <= 3:
            sig += 0.22 * amp * env * np.sin(2 * np.pi * fk * 1.0004 * t)
    felt = np.exp(-t / 0.045) * (1 - np.exp(-t / 0.002))
    sig += 0.12 * felt * np.sin(2 * np.pi * min(f * 2, 900) * t)
    e = np.minimum(1, t / 0.008)
    rel0 = int(dur * SR)
    if rel0 < n:
        e[rel0:] *= np.exp(-(t[rel0:] - dur) / 0.5)
    sig = lp(sig * e, 4200 + 2400 * bright)
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.42 * vel).astype(np.float32)


def pad_chord(midis, dur, att=1.6, rel=2.2, cut=900, detune=0.004, wob=0.12):
    dur = float(dur)
    n = int((dur + rel) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = np.zeros(n, np.float32)
    for m in midis:
        f = hz(m)
        for d in (-detune, 0.0, detune * 0.8):
            ph = 2 * np.pi * f * (1 + d) * t + rng.uniform(0, 6.28)
            for h in range(1, 6):
                if f * h > cut * 2.2:
                    break
                sig += (1.0 / h ** 1.9) * np.sin(h * ph + rng.uniform(0, 1))
    # slow filter sweep as a "breathing" pad
    trem = 1.0 + wob * np.sin(2 * np.pi * 0.07 * t)
    e = env_adsr(n, att, 1.5, 1.0, rel)
    sig = lp(sig * e * trem, cut, 2)
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.30).astype(np.float32)


def bowed_strings(midis, dur, att=1.2, rel=1.8, cut=2600, vib=5.2):
    dur = float(dur)
    n = int((dur + rel) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = np.zeros(n, np.float32)
    for m in midis:
        f = hz(m)
        vdelay = np.clip((t - 0.5) / 0.9, 0, 1)
        vibm = 1 + vdelay * 0.0055 * np.sin(2 * np.pi * vib * t)
        for d in (-0.003, 0.0, 0.0031):
            ph = 2 * np.pi * f * (1 + d) * vibm * t
            for h in range(1, 7):
                if f * h > cut * 1.6:
                    break
                w = (1.0 / h ** 1.25) * (1.0 if h % 2 else 0.72)
                sig += w * np.sin(h * ph + rng.uniform(0, 6.28))
    e = env_adsr(n, att, 1.2, 1.0, rel)
    sig = lp(sig * e, cut)
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.26).astype(np.float32)


def sub_drop(f0=54, f1=28, dur=1.5, amp=0.55):
    dur = float(dur)
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = f1 + (f0 - f1) * np.exp(-t / 0.18)
    ph = 2 * np.pi * np.cumsum(f) / SR
    e = np.minimum(1, t / 0.005) * np.exp(-t / (dur * 0.42))
    sig = np.sin(ph) * e
    sig = np.tanh(sig * 1.6) * amp
    return lp(sig, 120, 2).astype(np.float32)


def riser(dur=2.6, f0=180, f1=1800, amp=0.16):
    dur = float(dur)
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = f0 * (f1 / f0) ** (t / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    tone = 0.4 * np.sin(ph) + 0.2 * np.sin(2 * ph)
    noise = bp(rng.standard_normal(n).astype(np.float32), 900, 7000) * 0.5
    e = (t / dur) ** 2.2
    e[-int(0.06 * SR):] *= np.linspace(1, 0, int(0.06 * SR))
    sig = (tone + noise) * e
    return (sig / (np.max(np.abs(sig)) + 1e-9) * amp).astype(np.float32)


def projector_click(amp=0.22):
    n = int(0.09 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    click = rng.standard_normal(n).astype(np.float32) * np.exp(-t / 0.004)
    click = hp(click, 1200, 2)
    thump = np.sin(2 * np.pi * 78 * t) * np.exp(-t / 0.02)
    return ((click * 0.7 + thump * 0.5) * amp).astype(np.float32)


def paper_rustle(dur=0.6, amp=0.10):
    dur = float(dur)
    n = int(dur * SR)
    x = rng.standard_normal(n).astype(np.float32)
    x = bp(x, 1800, 9000)
    env = np.zeros(n, np.float32)
    k = 5
    for i in range(k):
        c = int(rng.uniform(0.05, 0.85) * n)
        w = int(rng.uniform(0.02, 0.07) * SR)
        seg = np.hanning(w) * rng.uniform(0.6, 1.0)
        env[c:c + w] = np.maximum(env[c:c + w], seg[: max(0, min(w, n - c))])
    return (x * env * amp).astype(np.float32)


def heartbeat(amp=0.30):
    n = int(0.55 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    def beat(t0, a):
        tt = np.clip(t - t0, 0, None)
        return np.sin(2 * np.pi * 46 * tt) * np.exp(-tt / 0.055) * a * (tt > 0)
    sig = beat(0.0, 1.0) + beat(0.17, 0.62)
    return lp(sig, 130) * amp


def whoosh(dur=0.9, amp=0.13, up=True):
    dur = float(dur)
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    x = bp(rng.standard_normal(n).astype(np.float32), 300, 6000)
    e = (t / dur) ** (1.6 if up else -1.2)
    e = np.clip(e, 0, 1)
    e[-int(0.1 * SR):] *= np.linspace(1, 0, int(0.1 * SR))
    return lp(x * e, 5000) * amp


def tape_stop(sig, start, dur=0.7):
    """Pitch-dropping 'tape stop' effect around [start, start+dur]."""
    s0 = int(start * SR)
    s1 = min(len(sig), s0 + int(dur * SR))
    seg = sig[s0:s1].copy()
    n = len(seg)
    src = np.linspace(0, n - 1, n) ** (1.0 + 0.12)
    idx = np.clip(src.astype(np.int64), 0, n - 1)
    out = seg[idx]
    out *= np.linspace(1, 0.05, n) ** 0.8
    sig[s0:s1] = out
    sig[s1:] *= 0.0
    return sig


def reverb_ir(rt=2.6, pre=0.03):
    n = int((rt + 0.3) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    dec = np.exp(-6.9 * t / rt)
    on = np.clip((t - pre) / 0.02, 0, 1)
    l = rng.standard_normal(n).astype(np.float32) * dec * on
    r = rng.standard_normal(n).astype(np.float32) * dec * on
    for d_ms, gl, gr in [(11, .5, .3), (19, .3, .45), (27, .28, .24), (41, .2, .3)]:
        i = int(d_ms / 1000 * SR)
        l[i] += gl
        r[i] += gr
    l, r = lp(l, 5200), lp(r, 5200)
    return l / np.sqrt(np.sum(l ** 2)), r / np.sqrt(np.sum(r ** 2))


# ---------------------------------------------------------------------------
# composition
# ---------------------------------------------------------------------------
# (start, end, D minor-ish roots, colour)
CHORDS = [
    (0.0, 6.2, [50, 57, 62, 65], "sparse"),        # Dm(add9)
    (6.2, 7.3, [46, 53, 58], "stab"),               # Bb
    (7.3, 12.0, [46, 53, 58, 62], "institution"),   # Bb / Bb/D
    (12.0, 16.1, [43, 50, 55, 60], "institution"),  # Gm7
    (16.1, 21.0, [45, 52, 57, 60], "classroom"),    # Am7
    (21.0, 26.5, [41, 48, 53, 57], "classroom"),    # F
    (26.5, 29.0, [43, 50, 55, 58], "values"),       # Gm
    (29.0, 33.0, [50, 57, 62, 65], "values"),       # Dm
    (33.0, 36.0, [45, 52, 57, 59], "values"),       # A7
    (36.0, 40.5, [46, 53, 58, 62], "proof"),        # Bb
    (40.5, 46.1, [41, 48, 53, 57, 60], "proof"),    # F
    (46.1, 47.0, [43, 50, 55, 58], "stab"),         # Gm
    (47.0, 53.5, [46, 53, 58, 62], "climax"),       # Bb
    (53.5, 59.0, [45, 52, 57, 61, 64], "climax"),   # A7
    (59.0, 62.0, [50, 57, 62, 66], "resolve"),      # Dmaj-ish resolve
]

# felt-piano motif (t, midi, dur, vel)
MOTIF = [
    (0.45, 74, 1.6, .50), (1.15, 77, 1.8, .44), (2.05, 81, 1.6, .46), (3.10, 79, 2.2, .40),
    (4.40, 77, 1.6, .42), (5.35, 74, 2.8, .46),
    (6.35, 72, 1.2, .46), (7.55, 74, 2.0, .44), (9.10, 79, 1.8, .46), (10.60, 82, 2.2, .48),
    (12.15, 79, 2.0, .44), (13.70, 77, 2.4, .42), (15.30, 74, 1.8, .46),
    (16.35, 69, 1.4, .50), (17.20, 72, 1.4, .46), (18.05, 77, 1.8, .50), (19.40, 76, 1.8, .46),
    (20.30, 72, 1.6, .44), (21.30, 69, 1.8, .46), (22.55, 72, 1.8, .50), (23.90, 77, 2.4, .52),
    (25.20, 81, 2.2, .46), (26.60, 79, 1.8, .44),
    (27.35, 70, 1.8, .40), (28.60, 74, 1.8, .40), (29.90, 79, 2.0, .42), (31.30, 77, 2.0, .40),
    (32.60, 74, 2.0, .42), (33.85, 73, 2.2, .40), (35.15, 69, 2.2, .42),
    (36.45, 74, 1.4, .54), (37.20, 77, 1.4, .52), (38.05, 82, 1.6, .56), (39.10, 81, 1.8, .52),
    (40.30, 77, 1.6, .54), (41.25, 74, 1.4, .50), (42.15, 79, 1.6, .56), (43.30, 84, 2.2, .58),
    (44.70, 81, 2.0, .54), (45.70, 79, 1.6, .48),
    (47.55, 74, 1.8, .52), (48.75, 79, 1.8, .54), (50.10, 82, 2.2, .56), (51.65, 86, 2.6, .58),
    (53.90, 81, 1.8, .54), (55.05, 85, 2.0, .56), (56.60, 89, 2.6, .52),
    (59.20, 74, 3.2, .50), (60.10, 81, 3.0, .42), (60.80, 74, 2.4, .36),
]


def compose():
    music = np.zeros((2, N), np.float32)
    wet = np.zeros((2, N), np.float32)
    sfx = np.zeros((2, N), np.float32)

    # --- pads and strings ---
    for t0, t1, notes, colour in CHORDS:
        dur = t1 - t0
        cut = {"sparse": 620, "stab": 700, "institution": 900, "classroom": 1100,
               "values": 760, "proof": 1250, "climax": 1400, "resolve": 800}[colour]
        amp = {"sparse": 0.55, "stab": 0.5, "institution": 0.8, "classroom": 0.85,
               "values": 0.8, "proof": 0.95, "climax": 1.0, "resolve": 0.7}[colour]
        p = pad_chord(notes, dur, att=1.4 if colour != "stab" else 0.35,
                      rel=2.0, cut=cut, wob=0.10)
        place(music, p, t0, amp * 0.9, 0.0)
        place(wet, p, t0, amp * 0.7, 0.0)
        # low strings from the institution chapter on
        if colour in ("institution", "classroom", "values", "proof", "climax", "resolve"):
            cello_notes = [n - 12 for n in notes[:3]]
            s = bowed_strings(cello_notes, dur, att=1.1, rel=1.6, cut=1500, vib=4.6)
            place(music, s, t0, 0.60 * amp, -0.22)
            place(wet, s, t0, 0.55 * amp, -0.22)
            hi = [n + 12 for n in notes[1:4]]
            s2 = bowed_strings(hi, dur, att=1.8, rel=2.0, cut=2400, vib=5.4)
            place(music, s2, t0, 0.26 * amp, 0.26)
            place(wet, s2, t0, 0.34 * amp, 0.26)

    # --- felt piano motif ---
    for t, m, d, v in MOTIF:
        p = felt_piano(m, d, vel=v, bright=0.35 if t < 27 else 0.5)
        place(music, p, t, 0.95, 0.10)
        place(wet, p, t, 0.55, 0.10)

    # --- low pulse under the proof / climax ---
    pulse_t = 36.45
    beat = 0.62
    i = 0
    while pulse_t < 58.4:
        amp = 0.16 if pulse_t < 47 else 0.22
        k = sub_drop(46, 34, 0.30, amp)
        place(music, k, pulse_t, 1.0, 0.0)
        if i % 2 == 1:
            sh = paper_rustle(0.12, 0.05)
            place(sfx, sh, pulse_t + 0.02, 0.9, 0.3)
        pulse_t += beat
        i += 1

    # --- SFX: projector clicks, drops, risers, whooshes ---
    click_t = 0.0
    while click_t < 7.3:
        place(sfx, projector_click(0.16), click_t, 1.0, rng.uniform(-0.3, 0.3))
        click_t += 0.5
    for t in (6.2, 15.3, 26.5, 36.0, 46.1):
        place(sfx, sub_drop(58, 26, 1.3, 0.42), t + 0.02)
        place(sfx, whoosh(0.8, 0.10, up=True), t - 0.55)
    place(sfx, riser(2.2, 140, 1400, 0.13), 44.0)
    place(sfx, sub_drop(60, 24, 2.2, 0.55), 47.0)
    place(sfx, riser(3.0, 120, 2000, 0.16), 53.6)
    place(sfx, sub_drop(56, 22, 2.6, 0.5), 59.0)
    # heartbeats under the achievement / values beat
    for t in (28.4, 29.0, 33.2, 33.8, 43.0, 43.6):
        place(sfx, heartbeat(0.17), t, 1.0, 0.0)
    # paper rustles on the archive-card beats
    for t in (17.0, 17.5, 21.8, 22.3, 38.0, 38.9, 40.6, 41.4):
        place(sfx, paper_rustle(0.5, 0.12), t, 1.0, rng.uniform(-0.45, 0.45))
    # final page turn
    place(sfx, paper_rustle(0.9, 0.16), 52.6, 1.0, 0.0)

    # --- reverb, mix ---
    irL, irR = reverb_ir(2.8)
    wl = fftconvolve(wet[0], irL, mode="full")[:N]
    wr = fftconvolve(wet[1], irR, mode="full")[:N]
    mus = music * 0.52 + np.vstack([wl, wr]) * 0.44
    sfxw = np.vstack([fftconvolve(sfx[0], irL, mode="full")[:N],
                      fftconvolve(sfx[1], irR, mode="full")[:N]])
    sfx = sfx * 0.7 + sfxw * 0.22

    # fade in / out and taper
    fi = int(0.7 * SR)
    mus[:, :fi] *= np.linspace(0, 1, fi) ** 1.5
    fo = int(4.0 * SR)
    mus[:, -fo:] *= np.linspace(1, 0, fo) ** 1.6
    sfx[:, -int(2.4 * SR):] *= np.linspace(1, 0, int(2.4 * SR)) ** 1.5

    # tape-stop on the whole bed into the final card
    mus = np.vstack([tape_stop(mus[0].copy(), 60.7, 0.8),
                     tape_stop(mus[1].copy(), 60.7, 0.8)])

    # gentle bus glue
    bus = mus + sfx
    pk = np.max(np.abs(bus)) + 1e-9
    bus = bus / pk * 0.85
    return bus, mus, sfx


# ---------------------------------------------------------------------------
# voiceover + final mix
# ---------------------------------------------------------------------------
def load_vo():
    p = os.path.join(BUILD, "vo_48k.wav")
    subprocess.run([FFMPEG, "-y", "-i", os.path.join(ROOT, "voiceover-bengali.wav"),
                    "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", p],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with wave.open(p, "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    if len(x) < N:
        x = np.pad(x, (0, N - len(x)))
    return x[:N]


def duck_gain(vo, depth=0.68):
    blk = 128
    n = len(vo) // blk
    env = np.zeros(n, np.float32)
    a = np.exp(-blk / (0.08 * SR))
    r = np.exp(-blk / (0.45 * SR))
    cur = 0.0
    for i in range(n):
        v = float(np.sqrt(np.mean(vo[i * blk:(i + 1) * blk] ** 2)))
        cur = (a * cur + (1 - a) * v) if v > cur else (r * cur + (1 - r) * v)
        env[i] = cur
    e = np.interp(np.arange(len(vo)), np.arange(n) * blk, env)
    speech = np.clip((e - 0.010) / 0.045, 0, 1)
    return 1.0 - depth * speech


def write_wav(path, stereo):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.clip(stereo, -0.999, 0.999)
    inter = np.empty((x.shape[1], 2), np.int16)
    inter[:, 0] = (x[0] * 32767).astype(np.int16)
    inter[:, 1] = (x[1] * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(inter.tobytes())


def main():
    os.makedirs(MIXDIR, exist_ok=True)
    bus, mus, sfx = compose()
    vo = load_vo()
    dg = duck_gain(vo)
    music_ducked = bus * dg[None, :]
    mix = vo[None, :] * 0.92 + music_ducked
    raw = os.path.join(MIXDIR, "mix_raw.wav")
    write_wav(raw, mix)
    write_wav(os.path.join(MIXDIR, "music_stem.wav"), music_ducked)
    write_wav(os.path.join(MIXDIR, "sfx_stem.wav"), sfx)

    out = os.path.join(MIXDIR, "master_mix.wav")
    subprocess.run([FFMPEG, "-y", "-i", raw, "-af",
                    "loudnorm=I=-14:TP=-1.5:LRA=9", "-ar", str(SR), "-ac", "2",
                    "-c:a", "pcm_s16le", out],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", out)


if __name__ == "__main__":
    main()
