"""Four signature ear-test recipes calibrating anime impact & cinematic organic SFX.

1. fire_force_explosion:  Restrained tension -> stereo vacuum pull -> 90 ms hit-stop ->
                          transient crack + real PD explosion + Koyama overdriven sub drop
                          -> muffled ear-ring tail opening back up.
2. jojo_time_stop:        Ticking world -> variable-speed pitch-dive + distorted bass warp
                          -> 80 ms vacuum break -> massive sub drop -> frozen heartbeat thumps.
3. anime_flash_cut:       Calm air -> stereo whoosh -> 60 ms silence -> cold metallic razor
                          flash -> suspended tension -> delayed heavy sub-bass drop.
4. cinematic_deep_whale:  REAL CC0 humpback whale recording (zero fake whale synthesis)
                          -> underwater EQ warmth + subtle ocean pressure bed + dark reverb.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np

from engine.dsp import (
    SR,
    apply_fade,
    apply_sox_reverb,
    cut_with_microfade,
    db_to_lin,
    fft_filter,
    find_loudest_window,
    find_peak_index,
    koyama_overdrive,
    load_audio_ffmpeg,
    make_noise,
    multi_stage_pitch_sweep,
    normalize_peak,
    normalize_rms,
    pitch_sweep_sine,
    place,
    stereo_widen_high,
    sweep_filter,
    time_warp_resample,
    trim_leading_silence,
)


def _make_transient_crack(dur_sec: float = 0.045, seed: int = 101) -> np.ndarray:
    """Razor-sharp 0-5 ms white/high-mid transient crack for anime impact punch."""
    n = int(round(dur_sec * SR))
    t = np.linspace(0.0, dur_sec, n, endpoint=False)
    noise = make_noise(dur_sec, color="white", stereo=True, seed=seed)
    noise = fft_filter(noise, hp_hz=900.0, lp_hz=11000.0, slope_oct=0.4)
    # Ultra-fast whip snap + slight body bite
    env = np.exp(-t / 0.0045) * 0.78 + np.exp(-t / 0.014) * 0.22
    snap = noise * env[:, None]
    # Add short high-mid punch sine (900 -> 140 Hz in 12 ms)
    body = pitch_sweep_sine(dur_sec, 920.0, 140.0, curve=0.55) * np.exp(-t / 0.009)
    out = snap + body[:, None] * 0.55
    return normalize_peak(apply_fade(out, fade_in_ms=0.3, fade_out_ms=5.0), -1.0)


def _make_clock_tick(bright: bool = True, seed: int = 7) -> np.ndarray:
    """Crisp mechanical clock tick/tock (real-feeling short transient + wood/brass ping)."""
    dur = 0.055
    n = int(round(dur * SR))
    t = np.linspace(0.0, dur, n, endpoint=False)
    base_f = 2450.0 if bright else 1880.0
    ping = (
        np.sin(2.0 * np.pi * base_f * t) * np.exp(-t / 0.0055)
        + 0.45 * np.sin(2.0 * np.pi * (base_f * 1.47) * t) * np.exp(-t / 0.003)
        + 0.30 * np.sin(2.0 * np.pi * 620.0 * t) * np.exp(-t / 0.004)
    )
    click = make_noise(dur, color="white", stereo=False, seed=seed)[:, 0]
    click = fft_filter(click, hp_hz=2200.0, lp_hz=9000.0)[:, 0] * np.exp(-t / 0.0018)
    mono = ping * 0.65 + click * 0.75
    return normalize_peak(apply_fade(np.column_stack((mono, mono)), fade_in_ms=0.2, fade_out_ms=4.0), -3.0)


def fire_force_explosion(assets_dir: Path) -> np.ndarray:
    """Recipe 1: Fire Force / Koyama style vacuum -> 90 ms silence -> dirty sub explosion."""
    dur = 6.5
    n_total = int(round(dur * SR))
    canvas = np.zeros((n_total, 2), dtype=np.float64)
    impact_t = 1.77
    silence_start = 1.68

    # 0) Load REAL Public Domain explosion and pitch down -3.5 semitones for colossal scale
    raw_exp = load_audio_ffmpeg(assets_dir / "explosion_pd.ogg", sr=SR, pitch_semitones=-3.5)
    raw_exp = trim_leading_silence(raw_exp, threshold_db=-42.0, pad_ms=2.0)
    raw_exp = fft_filter(raw_exp, hp_hz=28.0, lp_hz=12000.0)
    exp_pk_idx = find_peak_index(raw_exp, smooth_ms=3.0)
    exp_pk_sec = exp_pk_idx / SR

    # 1) Restrained dark tension bed (0.00 -> 1.665s) — quieter so impact contrast slams harder
    bed = make_noise(1.68, color="brown", stereo=True, seed=11)
    bed = fft_filter(bed, hp_hz=35.0, lp_hz=240.0)
    t_bed = np.linspace(0.0, 1.0, bed.shape[0])
    bed *= (0.65 + 0.35 * np.sin(2.0 * np.pi * 0.65 * t_bed))[:, None]
    bed = apply_fade(normalize_rms(bed, -28.5), fade_in_ms=140.0, fade_out_ms=8.0)
    place(canvas, bed, 0.0)

    # Low ominous hum rising slightly into vacuum
    hum_n = int(round(1.665 * SR))
    th = np.linspace(0.0, 1.665, hum_n, endpoint=False)
    hum_mono = (
        np.sin(2.0 * np.pi * 55.0 * th) * 0.7
        + np.sin(2.0 * np.pi * 82.41 * th) * 0.35
    ) * (0.35 + 0.65 * (th / 1.665) ** 2.2)
    hum = apply_fade(normalize_rms(hum_mono, -29.5), fade_in_ms=180.0, fade_out_ms=6.0)
    place(canvas, hum, 0.0)

    # 2) Wide stereo vacuum pull (1.14 -> 1.665s): reverse explosion swell + rising bandpass suction
    vac_dur = 0.525
    rev_len = int(round(vac_dur * SR))
    rev_src = raw_exp[min(exp_pk_idx, max(0, raw_exp.shape[0] - rev_len)) :][:rev_len]
    if rev_src.shape[0] < rev_len:
        rev_src = np.pad(rev_src, ((0, rev_len - rev_src.shape[0]), (0, 0)))
    rev_exp = rev_src[::-1].copy()
    rev_exp = apply_sox_reverb(rev_exp, reverberance=84, hf_damping=42, room_scale=92, wet_only=True, tail_sec=0.35)[:rev_len]
    rev_exp = sweep_filter(
        rev_exp,
        hp_curve=lambda u: 110.0 * (1.0 + 3.4 * u),
        lp_curve=lambda u: 900.0 + 5800.0 * (u ** 1.7),
    )
    tv = np.linspace(0.0, 1.0, rev_len)
    rev_exp *= (tv ** 2.2)[:, None]
    rev_exp = stereo_widen_high(normalize_peak(rev_exp, -4.5), split_hz=180.0, haas_ms=13.0, mix=0.52)
    place(canvas, apply_fade(rev_exp, fade_in_ms=25.0, fade_out_ms=2.0), 1.14)

    # Air-suction noise sweep pulling everything into the silence point
    suck = make_noise(vac_dur, color="pink", stereo=True, seed=23)
    suck = sweep_filter(
        suck,
        hp_curve=lambda u: 95.0 * (12.0 ** u),
        lp_curve=lambda u: 650.0 * (11.0 ** u),
    )
    suck *= (tv ** 2.5)[:, None]
    suck = apply_fade(normalize_peak(suck, -7.0), fade_in_ms=18.0, fade_out_ms=2.0)
    place(canvas, suck, 1.14)

    # Hard cut BEFORE impact for dramatic 105 ms audio hit-stop (1.665 -> 1.77s)
    silence_start = 1.665
    canvas = cut_with_microfade(canvas, silence_start, impact_t, fade_ms=2.0)

    # 3) IMPACT LAYER A: Razor transient crack (first 5 ms bite)
    crack = _make_transient_crack(dur_sec=0.06, seed=103)
    place(canvas, crack, impact_t, gain_db=-0.5)

    # 4) IMPACT LAYER B: Real Public Domain explosion body, peak-aligned exactly to impact_t
    exp_body = normalize_peak(raw_exp, -1.0)
    # Give explosion body a wide stereo tail using SoX reverb (HP filtered at 120 Hz to avoid mud)
    exp_verb = apply_sox_reverb(exp_body, reverberance=88, hf_damping=58, room_scale=96, pre_delay_ms=22, wet_only=True, tail_sec=2.6)
    exp_verb = fft_filter(exp_verb, hp_hz=120.0, lp_hz=6500.0)
    place(canvas, exp_body, impact_t - exp_pk_sec, gain_db=-0.8)
    place(canvas, normalize_peak(exp_verb, -7.0), impact_t - exp_pk_sec + 0.015)

    # 5) IMPACT LAYER C: Signature Koyama overdriven sub-bass drop
    drop_dur = 2.6
    n_drop = int(round(drop_dur * SR))
    td = np.linspace(0.0, drop_dur, n_drop, endpoint=False)
    drop_sine = multi_stage_pitch_sweep(
        [
            (0.095, 148.0, 48.0, 0.45),   # violent chest slam
            (1.150, 48.0, 27.5, 0.85),    # massive seismic sink
            (drop_dur - 1.245, 27.5, 23.0, 1.0),
        ]
    )
    # Ensure exact length match
    drop_sine = drop_sine[:n_drop]
    drop_env = (1.0 - np.exp(-td / 0.002)) * np.exp(-td / 0.96)
    # Add aggressive grit burst in first 320 ms that mellows into thick sub rumble
    grit_env = np.exp(-td / 0.30)
    sub_driven = koyama_overdrive(
        drop_sine * drop_env,
        drive=8.8,
        asymmetry=0.24,
        grit_mix=0.28,
        sub_split_hz=64.0,
        upper_lp_hz=1400.0,
        crush_step=3,
    )
    # Blend clean sub with heavier grit early on
    sub_clean = fft_filter(drop_sine * drop_env, hp_hz=20.0, lp_hz=68.0)
    koyama_drop = sub_clean * 0.55 + sub_driven * (0.65 + 0.35 * grit_env[:, None])
    koyama_drop = stereo_widen_high(normalize_peak(koyama_drop, -1.0), split_hz=110.0, haas_ms=9.0, mix=0.30)
    place(canvas, apply_fade(koyama_drop, fade_in_ms=0.5, fade_out_ms=260.0), impact_t)

    # 6) Subtle debris crackle / fiery shimmer tail (real organic texture feel, high-passed)
    debris = make_noise(2.8, color="pink", stereo=True, seed=31)
    debris = fft_filter(debris, hp_hz=600.0, lp_hz=4800.0)
    t_deb = np.linspace(0.0, 2.8, debris.shape[0])
    # Random micro-crackles
    rng = np.random.default_rng(32)
    pops = (rng.random(debris.shape[0]) > 0.996).astype(np.float64)
    pop_env = np.convolve(pops, np.exp(-np.arange(480) / 70.0), mode="same")
    debris = debris * (0.35 + 1.2 * pop_env[:, None]) * np.exp(-t_deb / 1.1)[:, None]
    place(canvas, apply_fade(normalize_peak(debris, -13.5), fade_in_ms=12.0, fade_out_ms=400.0), impact_t + 0.08)

    # 7) Post-explosion ear-muffling shock (2.25s -> 5.8s): low-pass drops hard then breathes back open
    muffle_start = int(round(2.20 * SR))
    muffle_end = int(round(5.90 * SR))
    seg = canvas[muffle_start:muffle_end]
    muffled = sweep_filter(
        seg,
        lp_curve=lambda u: 420.0 + 9500.0 * (np.clip((u - 0.12) / 0.88, 0.0, 1.0) ** 2.1),
    )
    # Smooth crossfade in/out
    mix_len = seg.shape[0]
    mix_env = np.ones(mix_len)
    xf_in = int(round(0.18 * SR))
    xf_out = int(round(0.45 * SR))
    mix_env[:xf_in] = np.linspace(0.0, 1.0, xf_in)
    mix_env[-xf_out:] = np.linspace(1.0, 0.0, xf_out)
    canvas[muffle_start:muffle_end] = seg * (1.0 - mix_env[:, None]) + muffled * mix_env[:, None]

    # Subtle high ear-ringing whisper right after shock (very restrained, never painful)
    ring_dur = 2.6
    tr = np.linspace(0.0, ring_dur, int(round(ring_dur * SR)), endpoint=False)
    ring = np.sin(2.0 * np.pi * 4120.0 * tr) * np.sin(np.pi * np.clip(tr / ring_dur, 0.0, 1.0)) ** 1.3
    ring = np.exp(-tr / 1.45) * ring
    place(canvas, normalize_peak(np.column_stack((ring, ring)), -33.0), impact_t + 0.28)

    # Clean silence guard (ensure 1.68 -> 1.77 stays truly dead silent)
    canvas = cut_with_microfade(canvas, silence_start, impact_t, fade_ms=2.0)
    return apply_fade(canvas, fade_in_ms=20.0, fade_out_ms=350.0)


def jojo_time_stop(assets_dir: Path) -> np.ndarray:
    """Recipe 2: JoJo / ZA WARUDO style ticking world -> pitch-dive warp -> sub drop -> frozen beats."""
    del assets_dir  # Pure mechanical/dimensional DSP showcase
    dur = 6.0
    n_total = int(round(dur * SR))
    canvas = np.zeros((n_total, 2), dtype=np.float64)

    # 1) Build living world (0.0 -> 1.68s) with crisp clock ticks + subtle clean room tone
    world_dur = 1.70
    world = np.zeros((int(round(world_dur * SR)), 2), dtype=np.float64)
    room = make_noise(world_dur, color="brown", stereo=True, seed=51)
    room = fft_filter(room, hp_hz=140.0, lp_hz=1600.0)
    place(world, normalize_rms(room, -36.0), 0.0)

    # Warm chord-ish faint clockroom tone
    tw = np.linspace(0.0, world_dur, world.shape[0], endpoint=False)
    amb_tone = (
        np.sin(2.0 * np.pi * 110.0 * tw) * 0.55
        + np.sin(2.0 * np.pi * 164.81 * tw) * 0.35
        + np.sin(2.0 * np.pi * 220.0 * tw) * 0.18
    )
    place(world, normalize_rms(amb_tone, -34.0), 0.0)

    # Crisp clock ticks clearly audible before and during the time-stop warp
    tick_hi = _make_clock_tick(bright=True, seed=61)
    tick_lo = _make_clock_tick(bright=False, seed=62)
    place(world, tick_hi, 0.12, gain_db=-0.5)
    place(world, tick_lo, 0.56, gain_db=-0.5)
    place(world, tick_hi, 1.00, gain_db=0.0)
    place(world, tick_lo, 1.24, gain_db=0.0)
    place(world, tick_hi, 1.46, gain_db=-0.5)

    # Split world at 1.00s: straight playback before, variable-speed pitch-dive after!
    split = int(round(1.00 * SR))
    pre = world[:split]
    dive_src = world[split:]
    warped = time_warp_resample(dive_src, speed_curve=lambda u: 1.0 - 0.85 * (u ** 1.25))
    warped = apply_fade(warped, fade_in_ms=4.0, fade_out_ms=6.0)
    place(canvas, pre, 0.0)
    place(canvas, warped, 1.00)

    # 2) Dimensional distorted bass/metallic pitch-dive (1.02 -> 1.65s) — heavy ZA WARUDO bwooo-WOOOM
    dive_dur = 0.63
    nd = int(round(dive_dur * SR))
    td = np.linspace(0.0, dive_dur, nd, endpoint=False)
    u = td / dive_dur
    # Dual detuned dive oscillators + brassy fifth + metallic ring-mod
    f_main = 250.0 * ((30.0 / 250.0) ** (u ** 0.70))
    ph1 = 2.0 * np.pi * np.cumsum(f_main) / SR
    ph2 = 2.0 * np.pi * np.cumsum(f_main * 1.036) / SR
    ph3 = 2.0 * np.pi * np.cumsum(f_main * 1.498) / SR
    f_ring = 410.0 * ((52.0 / 410.0) ** (u ** 0.82))
    ph_ring = 2.0 * np.pi * np.cumsum(f_ring) / SR
    dive_sig = np.sin(ph1) * 0.52 + np.sin(ph2) * 0.30 + np.sin(ph3) * 0.22
    ring_mod = dive_sig * (0.62 + 0.38 * np.sin(ph_ring))
    dive_env = (1.0 - np.exp(-td / 0.015)) * (0.48 + 0.52 * (u ** 1.1))
    dive_dirty = koyama_overdrive(
        ring_mod * dive_env,
        drive=8.2,
        asymmetry=0.22,
        grit_mix=0.30,
        sub_split_hz=60.0,
        upper_lp_hz=2100.0,
        crush_step=3,
    )
    dive_dirty = stereo_widen_high(normalize_peak(dive_dirty, -1.5), split_hz=125.0, haas_ms=15.0, mix=0.52)
    place(canvas, apply_fade(dive_dirty, fade_in_ms=10.0, fade_out_ms=3.0), 1.02)

    # Secondary crystalline metallic sheen plunging down
    shimmer = make_noise(dive_dur, color="white", stereo=True, seed=71)
    shimmer = sweep_filter(
        shimmer,
        hp_curve=lambda s: 2400.0 * ((220.0 / 2400.0) ** s),
        lp_curve=lambda s: 7800.0 * ((520.0 / 7800.0) ** s),
    )
    shimmer *= (u ** 1.4)[:, None]
    place(canvas, apply_fade(normalize_peak(shimmer, -11.5), fade_in_ms=20.0, fade_out_ms=3.0), 1.02)

    # 3) 80 ms vacuum break (1.65 -> 1.73s)
    canvas = cut_with_microfade(canvas, 1.65, 1.73, fade_ms=2.0)

    # 4) MASSIVE time-stop slam (1.73s)
    impact_t = 1.73
    slam_dur = 1.85
    ns = int(round(slam_dur * SR))
    ts = np.linspace(0.0, slam_dur, ns, endpoint=False)
    slam_wave = multi_stage_pitch_sweep(
        [
            (0.085, 118.0, 44.0, 0.42),
            (0.950, 44.0, 27.0, 0.85),
            (slam_dur - 1.035, 27.0, 22.0, 1.0),
        ]
    )[:ns]
    slam_env = (1.0 - np.exp(-ts / 0.0025)) * np.exp(-ts / 0.68)
    slam_dirty = koyama_overdrive(
        slam_wave * slam_env,
        drive=6.8,
        asymmetry=0.16,
        grit_mix=0.16,
        sub_split_hz=62.0,
        upper_lp_hz=850.0,
        crush_step=3,
    )
    slam_verb = apply_sox_reverb(slam_dirty, reverberance=86, hf_damping=55, room_scale=94, pre_delay_ms=15, wet_only=True, tail_sec=1.6)
    slam_verb = fft_filter(slam_verb, hp_hz=125.0, lp_hz=3800.0)
    place(canvas, normalize_peak(slam_dirty, -1.0), impact_t)
    place(canvas, normalize_peak(slam_verb, -10.5), impact_t + 0.01)

    # Sharp metallic lock transient on freeze frame
    lock = _make_transient_crack(dur_sec=0.04, seed=77)
    lock = fft_filter(lock, hp_hz=500.0, lp_hz=6800.0)
    place(canvas, lock, impact_t, gain_db=-4.5)

    # 5) Frozen vacuum void (2.8 -> 5.8s) with two slow ominous heartbeat/sub thumps
    void_bed = make_noise(3.4, color="brown", stereo=True, seed=81)
    void_bed = fft_filter(void_bed, hp_hz=28.0, lp_hz=115.0)
    place(canvas, apply_fade(normalize_rms(void_bed, -34.0), fade_in_ms=250.0, fade_out_ms=400.0), 2.55)

    for beat_t, beat_gain in [(3.55, -7.5), (4.68, -9.5)]:
        bd = 0.42
        tb = np.linspace(0.0, bd, int(round(bd * SR)), endpoint=False)
        hb1 = pitch_sweep_sine(bd, 64.0, 34.0, curve=0.6) * np.exp(-tb / 0.11)
        hb1 = fft_filter(hb1, hp_hz=24.0, lp_hz=160.0)
        place(canvas, apply_fade(normalize_peak(hb1, beat_gain), fade_in_ms=6.0, fade_out_ms=60.0), beat_t)

        # Tiny double-lub second pulse
        tb2 = np.linspace(0.0, 0.30, int(round(0.30 * SR)), endpoint=False)
        hb2 = pitch_sweep_sine(0.30, 56.0, 31.0, curve=0.7) * np.exp(-tb2 / 0.085)
        hb2 = fft_filter(hb2, hp_hz=24.0, lp_hz=145.0)
        place(canvas, apply_fade(normalize_peak(hb2, beat_gain - 5.5), fade_in_ms=6.0, fade_out_ms=50.0), beat_t + 0.21)

    return apply_fade(canvas, fade_in_ms=15.0, fade_out_ms=350.0)


def anime_flash_cut(assets_dir: Path) -> np.ndarray:
    """Recipe 3: Calm air -> whoosh -> 60 ms silence -> cold razor flash -> delayed sub drop."""
    del assets_dir  # Pure high-contrast anime cut showcase
    dur = 5.0
    n_total = int(round(dur * SR))
    canvas = np.zeros((n_total, 2), dtype=np.float64)

    # 1) Calm restrained air bed (0.0 -> 1.15s) — quieter for razor flash contrast
    air = make_noise(1.18, color="pink", stereo=True, seed=201)
    air = fft_filter(air, hp_hz=260.0, lp_hz=2100.0)
    place(canvas, apply_fade(normalize_rms(air, -35.0), fade_in_ms=120.0, fade_out_ms=10.0), 0.0)

    # 2) Fast stereo air-cutting whoosh (0.90 -> 1.15s)
    w_dur = 0.25
    nw = int(round(w_dur * SR))
    tw = np.linspace(0.0, 1.0, nw)
    whoosh = make_noise(w_dur, color="pink", stereo=True, seed=202)
    whoosh = sweep_filter(
        whoosh,
        hp_curve=lambda u: 250.0 * (8.0 ** u),
        lp_curve=lambda u: 1600.0 * (6.0 ** u),
    )
    # Pan sweep Left -> Right across the screen
    pan_l = np.cos(0.5 * np.pi * tw)
    pan_r = np.sin(0.5 * np.pi * tw)
    whoosh[:, 0] *= pan_l
    whoosh[:, 1] *= pan_r
    whoosh *= (np.sin(np.pi * tw) ** 0.85)[:, None]
    place(canvas, apply_fade(normalize_peak(whoosh, -6.5), fade_in_ms=6.0, fade_out_ms=2.0), 0.90)

    # 3) 60 ms razor silence (1.15 -> 1.21s)
    canvas = cut_with_microfade(canvas, 1.15, 1.21, fade_ms=1.5)

    # 4) Cold cinematic metallic razor flash (1.21s) — inharmonic steel modes, NOT cartoon "shing"
    cut_t = 1.21
    ring_dur = 1.05
    nr = int(round(ring_dur * SR))
    tr = np.linspace(0.0, ring_dur, nr, endpoint=False)
    # Inharmonic blade partials (slightly detuned L/R for cold icy stereo sheen)
    modes_hz = [1740.0, 2685.0, 3910.0, 5240.0, 7180.0]
    decays = [0.26, 0.22, 0.16, 0.11, 0.065]
    gains = [0.34, 0.30, 0.22, 0.16, 0.10]
    blade_l = np.zeros(nr)
    blade_r = np.zeros(nr)
    for f, dec, g in zip(modes_hz, decays, gains):
        env = (1.0 - np.exp(-tr / 0.0008)) * np.exp(-tr / dec)
        blade_l += np.sin(2.0 * np.pi * f * tr) * env * g
        blade_r += np.sin(2.0 * np.pi * (f * 1.007) * tr) * env * g
    blade = np.column_stack((blade_l, blade_r))
    # Ultra-crisp 2 ms whip attack
    blade_atk = _make_transient_crack(dur_sec=0.03, seed=205)
    blade_atk = fft_filter(blade_atk, hp_hz=1800.0, lp_hz=14000.0)
    blade_verb = apply_sox_reverb(blade, reverberance=78, hf_damping=42, room_scale=88, pre_delay_ms=10, wet_only=True, tail_sec=0.8)
    blade_verb = fft_filter(blade_verb, hp_hz=1400.0, lp_hz=10000.0)
    place(canvas, normalize_peak(blade, -5.5), cut_t)
    place(canvas, blade_atk, cut_t, gain_db=-3.0)
    place(canvas, normalize_peak(blade_verb, -14.0), cut_t + 0.01)

    # 5) Suspended eerie pause (1.21 -> 1.75s): blade shimmer decays while world holds its breath
    # 6) Delayed heavy sub-bass drop (1.75s) — "did it cut? ... BOOM"
    drop_t = 1.75
    d_dur = 1.95
    nd = int(round(d_dur * SR))
    td = np.linspace(0.0, d_dur, nd, endpoint=False)
    drop_wave = multi_stage_pitch_sweep(
        [
            (0.075, 108.0, 42.0, 0.45),
            (0.950, 42.0, 29.0, 0.90),
            (d_dur - 1.025, 29.0, 25.0, 1.0),
        ]
    )[:nd]
    drop_env = (1.0 - np.exp(-td / 0.0025)) * np.exp(-td / 0.62)
    heavy = koyama_overdrive(
        drop_wave * drop_env,
        drive=6.2,
        asymmetry=0.16,
        grit_mix=0.18,
        sub_split_hz=62.0,
        upper_lp_hz=920.0,
        crush_step=3,
    )
    # Short dark punch body + tight room reverb
    thud = make_noise(0.18, color="brown", stereo=True, seed=210)
    thud = fft_filter(thud, hp_hz=40.0, lp_hz=280.0) * np.exp(-np.linspace(0.0, 0.18, int(round(0.18 * SR))) / 0.055)[:, None]
    verb = apply_sox_reverb(heavy, reverberance=70, hf_damping=68, room_scale=80, pre_delay_ms=14, wet_only=True, tail_sec=1.2)
    verb = fft_filter(verb, hp_hz=120.0, lp_hz=3200.0)

    place(canvas, normalize_peak(heavy, -1.0), drop_t)
    place(canvas, normalize_peak(thud, -6.0), drop_t)
    place(canvas, normalize_peak(verb, -12.0), drop_t + 0.01)

    return apply_fade(canvas, fade_in_ms=20.0, fade_out_ms=320.0)


def cinematic_deep_whale(assets_dir: Path) -> np.ndarray:
    """Recipe 4: REAL CC0 humpback whale recording processed for haunting underwater cinema."""
    dur = 8.0
    n_total = int(round(dur * SR))
    canvas = np.zeros((n_total, 2), dtype=np.float64)

    # Load REAL CC0 humpback whale song (ZERO fake sine synthesis!)
    # Shift down -2.0 semitones (natural tape-style scale for colossal deep-ocean gravity)
    raw_cc0 = load_audio_ffmpeg(assets_dir / "humpback_whale_cc0.ogg", sr=SR, pitch_semitones=-2.0)
    # Warm underwater EQ: clean sub-rumble & soften bright high-mids before picking richest window
    clean_cc0 = fft_filter(raw_cc0, hp_hz=38.0, lp_hz=2150.0, slope_oct=0.45)
    w0, w1 = find_loudest_window(clean_cc0, window_sec=6.2, sr=SR, hop_sec=0.25)
    whale = clean_cc0[w0:w1].copy()

    whale = apply_fade(whale, fade_in_ms=550.0, fade_out_ms=950.0, curve=1.4)
    whale = normalize_rms(whale, -19.0)

    # Create massive dark underwater cathedral reverb (warm hf_damping=82 so no shrillness)
    whale_verb = apply_sox_reverb(
        whale,
        reverberance=88.0,
        hf_damping=82.0,
        room_scale=100.0,
        stereo_depth=100.0,
        pre_delay_ms=48.0,
        wet_only=True,
        tail_sec=2.0,
    )
    whale_verb = fft_filter(whale_verb, hp_hz=75.0, lp_hz=1750.0, slope_oct=0.5)

    # Place real whale dry (slightly centered) + wide deep underwater reverb
    place(canvas, whale, 0.75, gain_db=-1.5)
    place(canvas, normalize_rms(whale_verb, -23.5), 0.75)

    # Restrained deep ocean pressure bed (slowly breathing brown noise 42 -> 150 Hz)
    ocean = make_noise(dur, color="brown", stereo=True, seed=301)
    ocean = fft_filter(ocean, hp_hz=32.0, lp_hz=155.0, slope_oct=0.45)
    t_oc = np.linspace(0.0, dur, n_total, endpoint=False)
    swell = 0.72 + 0.28 * np.sin(2.0 * np.pi * (t_oc / 6.8) - 0.6)
    ocean *= swell[:, None]
    place(canvas, apply_fade(normalize_rms(ocean, -28.0), fade_in_ms=450.0, fade_out_ms=700.0), 0.0)

    # Subtle distant sub-water current shimmer (160 -> 420 Hz, very quiet)
    current = make_noise(dur, color="pink", stereo=True, seed=302)
    current = fft_filter(current, hp_hz=160.0, lp_hz=420.0, slope_oct=0.5)
    current *= (0.65 + 0.35 * np.sin(2.0 * np.pi * (t_oc / 5.2) + 1.1))[:, None]
    place(canvas, apply_fade(normalize_rms(current, -37.0), fade_in_ms=600.0, fade_out_ms=800.0), 0.0)

    return apply_fade(canvas, fade_in_ms=200.0, fade_out_ms=500.0)


from engine.swords import sword_fight  # noqa: E402

RECIPES = {
    "01_fire_force_explosion": fire_force_explosion,
    "02_jojo_time_stop": jojo_time_stop,
    "03_anime_flash_cut": anime_flash_cut,
    "04_cinematic_deep_whale": cinematic_deep_whale,
    "05_sword_fight_thin": partial(sword_fight, character="thin"),
    "06_sword_fight_heavy": partial(sword_fight, character="heavy"),
    "07_sword_fight_grinding": partial(sword_fight, character="grinding"),
    "08_sword_fight_anime": partial(sword_fight, character="anime"),
}
