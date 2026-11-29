import os
import wave
import subprocess
import numpy as np
from scipy.signal import butter, sosfiltfilt, fftconvolve

SR = 48000
DURATION = 62.0
N_SAMPLES = int(SR * DURATION)

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

BUILD_DIR = os.environ.get("VIDEO_BUILD_DIR", "/tmp/video_build")


def load_wav_48k(path):
    tmp = path + ".48k.wav"
    subprocess.run(
        [FFMPEG, "-y", "-i", path, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", tmp],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    with wave.open(tmp, "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    os.remove(tmp)
    return data


def save_wav_stereo(path, audio_lr):
    assert np.all(np.isfinite(audio_lr)), f"Non-finite audio samples detected for {path}!"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    clipped = np.clip(audio_lr, -0.98, 0.98)
    interleaved = np.empty((clipped.shape[1], 2), dtype=np.int16)
    interleaved[:, 0] = (clipped[0] * 32767.0).astype(np.int16)
    interleaved[:, 1] = (clipped[1] * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(interleaved.tobytes())


def trim_silence(x, thresh=0.008, pad_pre=0.05, pad_post=0.12):
    idx = np.where(np.abs(x) > thresh)[0]
    if len(idx) == 0:
        return x
    i0 = max(0, idx[0] - int(pad_pre * SR))
    i1 = min(len(x), idx[-1] + int(pad_post * SR))
    y = x[i0:i1].copy()
    fade_in = min(int(0.015 * SR), len(y) // 4)
    fade_out = min(int(0.030 * SR), len(y) // 4)
    if fade_in > 0:
        y[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    if fade_out > 0:
        y[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    return y


def build_voiceover():
    vo_dir = os.path.join(BUILD_DIR, "vo")
    audio_dir = os.path.join(BUILD_DIR, "audio")
    os.makedirs(audio_dir, exist_ok=True)

    placements = [
        (os.path.join(vo_dir, "scene01.wav"), 1.30),
        (os.path.join(vo_dir, "scene02.wav"), 7.30),
        (os.path.join(vo_dir, "scene03.wav"), 16.10),
        (os.path.join(vo_dir, "scene04.wav"), 27.20),
        (os.path.join(vo_dir, "scene05.wav"), 36.65),
        (os.path.join(vo_dir, "scene06a.wav"), 47.00),
        (os.path.join(vo_dir, "scene06b.wav"), 51.85),
    ]
    vo_mono = np.zeros(N_SAMPLES, dtype=np.float32)
    for path, t_start in placements:
        clip = trim_silence(load_wav_48k(path))
        rms = np.sqrt(np.mean(clip ** 2) + 1e-12)
        clip = clip * (0.14 / rms)
        s0 = int(t_start * SR)
        s1 = min(N_SAMPLES, s0 + len(clip))
        vo_mono[s0:s1] += clip[: s1 - s0]
        print(f"VO placed {os.path.basename(path)} at {t_start:.2f}s .. {s1/SR:.2f}s")

    raw_path = os.path.join(audio_dir, "vo_raw.wav")
    save_wav_stereo(raw_path, np.vstack([vo_mono, vo_mono]))

    # Export clean 48kHz mono voiceover-bengali.wav (crisp broadcast speech, compact ~5.7MB for Git/PR)
    master_vo_path = "voiceover-bengali.wav"
    af = (
        "highpass=f=85,"
        "equalizer=f=180:t=q:w=1.2:g=1.5,"
        "equalizer=f=3200:t=q:w=1.5:g=2.0,"
        "equalizer=f=6800:t=q:w=1.8:g=-1.5,"
        "acompressor=threshold=-20dB:ratio=2.4:attack=12:release=140:makeup=1.5,"
        "loudnorm=I=-15.5:TP=-1.5:LRA=7"
    )
    subprocess.run(
        [FFMPEG, "-y", "-i", raw_path, "-af", af, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", master_vo_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    with wave.open(master_vo_path, "rb") as w:
        arr = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if len(arr) < N_SAMPLES:
        arr = np.pad(arr, (0, N_SAMPLES - len(arr)))
    else:
        arr = arr[:N_SAMPLES]
    return np.vstack([arr, arr])


def midi_to_hz(m):
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def synth_piano_note(midi, dur, vel=0.7):
    n = int((dur + 1.8) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f0 = midi_to_hz(midi)
    B = 0.00012 * (2.0 ** ((midi - 60) / 24.0))
    sig = np.zeros(n, dtype=np.float32)
    num_h = min(10, int((SR * 0.42) / max(f0, 40.0)))
    bright = 0.45 + 0.55 * vel
    for k in range(1, num_h + 1):
        fk = f0 * k * np.sqrt(1.0 + B * k * k)
        amp = 1.0 / (k ** (1.35 + (1.0 - bright) * 0.7))
        tau = (2.6 / (1.0 + 0.35 * (k - 1))) * (0.7 + 0.6 * (60.0 / max(midi, 36)))
        env = np.exp(-t / max(tau, 0.12))
        sig += amp * env * np.sin(2.0 * np.pi * fk * t + (k * 0.37))
        if k <= 4 and midi >= 48:
            sig += 0.32 * amp * env * np.sin(2.0 * np.pi * (fk * 1.00045) * t + 0.8)

    hammer_env = np.exp(-t / 0.012) * (1.0 - np.exp(-t / 0.0015))
    hammer = hammer_env * np.sin(2.0 * np.pi * min(f0 * 2.0, 700.0) * t) * 0.18
    att = np.minimum(1.0, t / 0.006)
    rel_start = int(dur * SR)
    rel = np.ones(n, dtype=np.float32)
    if rel_start < n:
        rt = np.arange(n - rel_start, dtype=np.float32) / SR
        rel[rel_start:] = np.exp(-rt / 0.55)
    out = (sig + hammer) * att * rel * (0.28 * vel)
    sos = butter(2, 4200, btype="low", fs=SR, output="sos")
    return sosfiltfilt(sos, out).astype(np.float32)


def synth_string_voice(midi, dur, amp=0.25, bow_att=0.45, bow_rel=0.80, vib_hz=5.1, vib_cents=10.0):
    n = int((dur + bow_rel + 0.2) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f0 = midi_to_hz(midi)
    vib_delay = np.clip((t - 0.35) / 0.6, 0.0, 1.0)
    vib = 1.0 + vib_delay * (vib_cents / 1200.0 * 0.693) * np.sin(2.0 * np.pi * vib_hz * t)
    sig = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(int(midi * 100 + dur * 10))
    for d in (-0.0022, 0.0, 0.0024):
        phase_inc = 2.0 * np.pi * f0 * (1.0 + d) * vib / SR
        ph = np.cumsum(phase_inc) + rng.uniform(0, 2 * np.pi)
        layer = np.zeros(n, dtype=np.float32)
        for h in range(1, 8):
            if f0 * h > 6500:
                break
            w = (1.0 / (h ** 1.15)) * (1.0 if h % 2 == 1 else 0.78)
            layer += w * np.sin(h * ph)
        sig += layer / 3.0

    att_s = max(int(bow_att * SR), 1)
    rel_s = max(int(bow_rel * SR), 1)
    env = np.ones(n, dtype=np.float32)
    env[:att_s] = 0.5 - 0.5 * np.cos(np.pi * np.arange(att_s) / att_s)
    end_idx = min(n, int((dur + bow_rel) * SR))
    rel_start = max(att_s, end_idx - rel_s)
    if end_idx > rel_start:
        L = end_idx - rel_start
        env[rel_start:end_idx] = 0.5 + 0.5 * np.cos(np.pi * np.arange(L) / L)
    env[end_idx:] = 0.0
    cutoff = min(3200.0, max(950.0, f0 * 4.5))
    sos = butter(3, cutoff, btype="low", fs=SR, output="sos")
    return (sosfiltfilt(sos, sig * env) * amp).astype(np.float32)


def synth_harp_shimmer(midi, dur=2.6, amp=0.14):
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f0 = midi_to_hz(midi)
    sig = (
        1.0 * np.exp(-t / 1.1) * np.sin(2 * np.pi * f0 * t)
        + 0.45 * np.exp(-t / 0.6) * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.16 * np.exp(-t / 0.3) * np.sin(2 * np.pi * 3 * f0 * t)
    )
    att = np.minimum(1.0, t / 0.008)
    rel = np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.3))
    return (sig * att * rel * amp).astype(np.float32)


def synth_soft_kick(amp=0.22):
    n = int(0.45 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    freq = 48.0 + 55.0 * np.exp(-t / 0.035)
    ph = 2.0 * np.pi * np.cumsum(freq) / SR
    env = np.exp(-t / 0.14) * np.minimum(1.0, t / 0.006)
    return (np.sin(ph) * env * amp).astype(np.float32)


def synth_soft_shaker(amp=0.045):
    n = int(0.11 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng(77)
    noise = rng.standard_normal(n).astype(np.float32)
    sos = butter(2, [3500, 7500], btype="band", fs=SR, output="sos")
    filt = sosfiltfilt(sos, noise)
    env = np.maximum(0.0, np.sin(np.pi * np.clip(t / 0.09, 0.0, 1.0))) ** 1.5
    return (filt * env * amp).astype(np.float32)


def build_concert_reverb_ir(rt60=2.3):
    n = int((rt60 + 0.4) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    rngL = np.random.default_rng(101)
    rngR = np.random.default_rng(202)
    decay = np.exp(-6.91 * t / rt60)
    onset = np.clip(t / 0.028, 0.0, 1.0)
    ir_L = rngL.standard_normal(n).astype(np.float32) * decay * onset
    ir_R = rngR.standard_normal(n).astype(np.float32) * decay * onset
    for delay_ms, gain_l, gain_r in [(14, 0.42, 0.28), (23, 0.26, 0.40), (35, 0.25, 0.22), (49, 0.18, 0.24)]:
        idx = int(delay_ms * 0.001 * SR)
        if idx < n:
            ir_L[idx] += gain_l
            ir_R[idx] += gain_r
    sos = butter(2, 3800, btype="low", fs=SR, output="sos")
    ir_L = sosfiltfilt(sos, ir_L)
    ir_R = sosfiltfilt(sos, ir_R)
    norm = np.sqrt(np.sum(ir_L ** 2) + 1e-12)
    return ir_L / norm, ir_R / norm


def add_stereo(buf_lr, mono_sig, t_sec, pan=0.0):
    s0 = int(t_sec * SR)
    if s0 >= buf_lr.shape[1] or s0 < 0:
        return
    s1 = min(buf_lr.shape[1], s0 + len(mono_sig))
    L = s1 - s0
    ang = (pan + 1.0) * 0.25 * np.pi
    buf_lr[0, s0:s1] += mono_sig[:L] * np.cos(ang)
    buf_lr[1, s0:s1] += mono_sig[:L] * np.sin(ang)


def compose_orchestral_score():
    dry = np.zeros((2, N_SAMPLES), dtype=np.float32)
    wet_src = np.zeros((2, N_SAMPLES), dtype=np.float32)
    BEAT = 0.80

    chords = [
        (0.00, 3.50, 38, [], [50, 57, 62, 66, 69, 66, 62, 57], 1),
        (3.50, 3.50, 37, [52, 61], [49, 57, 61, 64, 69, 64, 61, 57], 1),
        (7.00, 4.40, 35, [47, 54, 62, 66], [47, 54, 59, 62, 66, 62, 59, 54], 2),
        (11.40, 4.40, 43, [43, 55, 62, 67, 71], [43, 50, 55, 59, 62, 67, 62, 59], 2),
        (15.80, 3.80, 42, [50, 57, 62, 66, 74], [50, 57, 62, 66, 69, 66, 62, 57], 3),
        (19.60, 3.80, 43, [55, 62, 66, 71], [43, 50, 55, 62, 66, 62, 55, 50], 3),
        (23.40, 3.60, 45, [52, 57, 64, 69], [45, 52, 57, 61, 64, 61, 57, 52], 3),
        (27.00, 4.70, 40, [47, 55, 62, 67], [40, 47, 55, 59, 62, 59, 55, 47], 4),
        (31.70, 4.70, 45, [50, 57, 64, 69], [45, 52, 57, 62, 64, 61, 57, 52], 4),
        (36.40, 3.40, 43, [55, 59, 62, 67, 74], [55, 59, 62, 67, 71, 67, 62, 59], 5),
        (39.80, 3.40, 45, [57, 61, 64, 69, 76], [57, 61, 64, 69, 73, 69, 64, 61], 5),
        (43.20, 3.40, 35, [54, 59, 62, 66, 74], [47, 54, 59, 62, 66, 62, 59, 54], 5),
        (46.60, 3.60, 43, [55, 59, 62, 67, 71, 79], [55, 62, 67, 71, 74, 71, 67, 62], 6),
        (50.20, 3.60, 45, [57, 61, 64, 69, 76], [57, 64, 69, 73, 76, 73, 69, 64], 6),
        (53.80, 3.40, 42, [54, 57, 62, 66, 74, 78], [50, 57, 62, 66, 69, 66, 62, 57], 6),
        (57.20, 4.40, 38, [50, 57, 62, 66, 69, 74], [50, 57, 62, 66, 69, 74], 6),
    ]

    for idx, (t0, dur, bass, str_notes, arp, sc) in enumerate(chords):
        vel_b = 0.42 if sc == 1 else (0.62 if sc in (5, 6) else 0.52)
        p_bass = synth_piano_note(bass, dur * 0.92, vel=vel_b)
        add_stereo(dry, p_bass * 0.70, t0, pan=-0.10)
        add_stereo(wet_src, p_bass * 0.55, t0, pan=-0.10)

        step = 0.22 if (sc == 6 and idx == len(chords) - 1) else (dur / len(arp))
        for j, note in enumerate(arp):
            nt = t0 + j * step
            ndur = (dur - j * step + 0.8) if (sc == 6 and idx == len(chords) - 1) else max(step * 2.2, 1.1)
            vel = (0.36 + 0.04 * (j % 3)) if sc == 1 else (0.46 + 0.06 * (j % 2))
            if sc in (5, 6):
                vel += 0.08
            pn = synth_piano_note(note, ndur, vel=min(vel, 0.78))
            pan = -0.25 + 0.5 * (j / max(1, len(arp) - 1))
            add_stereo(dry, pn * 0.65, nt, pan=pan)
            add_stereo(wet_src, pn * 0.60, nt, pan=pan)

        for k, sm in enumerate(str_notes):
            s_amp = 0.10 if sc == 1 else (0.14 if sc in (2, 3, 4) else 0.18)
            if sm >= 72:
                s_amp *= 0.82
            sv = synth_string_voice(sm, dur, amp=s_amp, bow_att=0.55, bow_rel=0.90)
            pan = -0.45 + 0.90 * (k / max(1, len(str_notes) - 1))
            add_stereo(dry, sv * 0.45, t0, pan=pan)
            add_stereo(wet_src, sv * 0.85, t0, pan=pan)

        if sc >= 2:
            cello = synth_string_voice(bass + 12, dur, amp=0.14 if sc < 5 else 0.17, bow_att=0.50, bow_rel=0.80, vib_hz=4.5)
            add_stereo(dry, cello * 0.55, t0, pan=-0.18)
            add_stereo(wet_src, cello * 0.65, t0, pan=-0.18)

    melody_notes = [
        (5.60, 74, 1.3, 0.44), (6.20, 73, 1.2, 0.40),
        (7.00, 74, 1.4, 0.52), (11.40, 78, 1.6, 0.56), (14.80, 76, 1.3, 0.48),
        (15.80, 74, 1.2, 0.52), (19.60, 79, 1.2, 0.54), (20.40, 78, 1.2, 0.52), (26.20, 76, 1.4, 0.50),
        (27.00, 74, 1.6, 0.46), (31.70, 73, 1.6, 0.46), (35.50, 74, 1.4, 0.50),
        (36.40, 79, 1.0, 0.58), (38.00, 78, 1.0, 0.56), (39.80, 81, 1.2, 0.60), (43.20, 78, 1.4, 0.58),
        (46.60, 79, 1.5, 0.62), (50.20, 81, 1.5, 0.64), (53.80, 86, 1.8, 0.62), (57.20, 86, 4.5, 0.55),
    ]
    for mt, mm, mdur, mvel in melody_notes:
        mp = synth_piano_note(mm, mdur, vel=mvel)
        add_stereo(dry, mp * 0.55, mt, pan=0.15)
        add_stereo(wet_src, mp * 0.70, mt, pan=0.15)

    kick = synth_soft_kick(amp=0.18)
    shaker = synth_soft_shaker(amp=0.032)
    t_perc = 36.40
    beat_idx = 0
    while t_perc < 56.80:
        if beat_idx % 2 == 0:
            add_stereo(dry, kick, t_perc, pan=0.0)
            add_stereo(wet_src, kick * 0.25, t_perc, pan=0.0)
        else:
            add_stereo(dry, shaker, t_perc, pan=0.22 if beat_idx % 4 == 1 else -0.22)
        t_perc += BEAT
        beat_idx += 1

    t_sw = np.arange(int(2.4 * SR), dtype=np.float32) / SR
    open_swell = (
        np.maximum(0.0, np.sin(np.pi * np.clip(t_sw / 2.2, 0.0, 1.0))) ** 2
        * (0.04 * np.sin(2 * np.pi * 146.83 * t_sw) + 0.025 * np.sin(2 * np.pi * 293.66 * t_sw))
    )
    add_stereo(wet_src, open_swell, 0.0, pan=0.0)

    for t_cut, note in [(7.0, 74), (15.8, 78), (27.0, 74), (36.4, 79), (46.6, 83), (51.5, 86), (57.2, 86)]:
        sh = synth_harp_shimmer(note, dur=2.4, amp=0.11 if t_cut < 46 else 0.14)
        add_stereo(dry, sh * 0.40, t_cut, pan=0.18)
        add_stereo(wet_src, sh * 0.85, t_cut, pan=0.18)

    ir_L, ir_R = build_concert_reverb_ir(rt60=2.3)
    wet_L = fftconvolve(wet_src[0], ir_L, mode="full")[:N_SAMPLES]
    wet_R = fftconvolve(wet_src[1], ir_R, mode="full")[:N_SAMPLES]
    music = dry * 0.68 + np.vstack([wet_L, wet_R]) * 0.56

    fi = int(0.6 * SR)
    music[:, :fi] *= np.linspace(0.0, 1.0, fi)
    fo_start = int(59.2 * SR)
    fo_len = N_SAMPLES - fo_start
    fade_curve = 0.5 + 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fo_len))
    music[:, fo_start:] *= fade_curve

    pk = np.max(np.abs(music)) + 1e-9
    music = music * (0.48 / pk)
    return music


def mix_final_audio(vo_lr, music_lr):
    vo_mono = 0.5 * (vo_lr[0] + vo_lr[1])
    abs_vo = np.abs(vo_mono)
    blk = 64
    n_blk = N_SAMPLES // blk
    blk_env = np.zeros(n_blk, dtype=np.float32)
    att_b = np.exp(-blk / (0.10 * SR))
    rel_b = np.exp(-blk / (0.50 * SR))
    cur = 0.0
    for i in range(n_blk):
        v = float(np.sqrt(np.mean(abs_vo[i * blk : (i + 1) * blk] ** 2)))
        cur = (att_b * cur + (1.0 - att_b) * v) if v > cur else (rel_b * cur + (1.0 - rel_b) * v)
        blk_env[i] = cur
    env = np.interp(np.arange(N_SAMPLES), np.arange(n_blk) * blk, blk_env)

    speech_amt = np.clip((env - 0.012) / 0.045, 0.0, 1.0)
    duck_gain = 1.0 - 0.66 * speech_amt
    mix = vo_lr * 0.92 + music_lr * (duck_gain[None, :] * 0.62)

    audio_dir = os.path.join(BUILD_DIR, "audio")
    os.makedirs(audio_dir, exist_ok=True)
    raw_mix_path = os.path.join(audio_dir, "mix_raw.wav")
    master_mix_path = os.path.join(audio_dir, "master_mix.wav")
    save_wav_stereo(raw_mix_path, mix)

    subprocess.run(
        [
            FFMPEG, "-y", "-i", raw_mix_path,
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=9",
            "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", master_mix_path
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    print(f"Master mix saved: {master_mix_path}")


if __name__ == "__main__":
    vo = build_voiceover()
    mus = compose_orchestral_score()
    mix_final_audio(vo, mus)
    print("Audio production complete!")
