"""Parametric v2 hybrid SFX library (real CC0/PD organic textures + Koyama DSP).

Every generator returns (audio_stereo_f64, peak_offset_sec, meta) where:
  - peak_offset_sec is the exact offset of the primary transient/anchor inside the clip
    so the mixer can place `start_sec = t_hit - peak_offset_sec` with millisecond accuracy.
  - meta["source_type"] is one of: "dsp", "cc0_organic", "hybrid".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np

from engine.dsp import (
    SR,
    apply_fade,
    apply_sox_reverb,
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
    trim_leading_silence,
)
from engine.pack import GENERATORS as PACK_GENERATORS
from engine.swords import real_sword_clash, real_sword_duel, sword_clash, sword_lock, sword_swing

LibResult = Tuple[np.ndarray, float, Dict[str, Any]]

_ASSET_CACHE: Dict[Tuple[str, float], np.ndarray] = {}


def _load_cached(path: Path, pitch_semitones: float = 0.0) -> np.ndarray:
    key = (str(path.resolve()), round(pitch_semitones, 2))
    if key not in _ASSET_CACHE:
        _ASSET_CACHE[key] = load_audio_ffmpeg(path, sr=SR, pitch_semitones=pitch_semitones)
    return _ASSET_CACHE[key].copy()


def _best_transient_slice(
    audio: np.ndarray,
    dur_sec: float,
    pre_sec: float = 0.04,
    sr: int = SR,
    hp_hz: float | None = None,
) -> Tuple[np.ndarray, float]:
    """Find the sharpest real transient (e.g. real thunderbolt crack / rock snap) and slice around it."""
    sig = fft_filter(audio, hp_hz=hp_hz, lp_hz=None) if hp_hz else audio
    # Score 20 ms chunks by peak-to-mean contrast so we grab a crack, not steady rain
    env = np.max(np.abs(sig), axis=1)
    win = max(64, int(round(0.02 * sr)))
    n_win = max(1, env.shape[0] // win)
    reshaped = env[: n_win * win].reshape(n_win, win)
    pk = np.max(reshaped, axis=1)
    avg = np.mean(reshaped, axis=1) + 1e-6
    scores = pk * np.clip(pk / avg, 1.0, 4.0)
    # Avoid very first/last 0.1s
    margin = min(5, max(0, n_win // 10))
    if n_win > 2 * margin + 1:
        scores[:margin] = 0.0
        scores[-margin:] = 0.0
    best_i = int(np.argmax(scores)) * win
    peak_off = int(np.argmax(env[best_i : min(env.shape[0], best_i + win)])) + best_i

    pre = int(round(pre_sec * sr))
    total = int(round(dur_sec * sr))
    s0 = max(0, peak_off - pre)
    s1 = min(audio.shape[0], s0 + total)
    seg = audio[s0:s1].copy()
    if seg.shape[0] < total:
        seg = np.pad(seg, ((0, total - seg.shape[0]), (0, 0)))
    return seg, (peak_off - s0) / sr


def _transient_crack(dur_sec: float = 0.055, brightness_hz: float = 11000.0, seed: int = 101) -> np.ndarray:
    n = max(64, int(round(dur_sec * SR)))
    t = np.linspace(0.0, dur_sec, n, endpoint=False)
    noise = make_noise(dur_sec, color="white", stereo=True, seed=seed)
    noise = fft_filter(noise, hp_hz=900.0, lp_hz=brightness_hz, slope_oct=0.4)
    env = np.exp(-t / 0.0045) * 0.78 + np.exp(-t / 0.014) * 0.22
    snap = noise * env[:, None]
    body = pitch_sweep_sine(dur_sec, 940.0, 135.0, curve=0.52) * np.exp(-t / 0.009)
    out = snap + body[:, None] * 0.56
    return normalize_peak(apply_fade(out, fade_in_ms=0.3, fade_out_ms=5.0), -1.0)


# ---------------------------------------------------------------------------
# AMBIENCE (real CC0/PD textures + restrained atmospheric beds)
# ---------------------------------------------------------------------------


def fire_embers_bed(assets_dir: Path, duration: float = 5.0, intensity: float = 0.65, **params: Any) -> LibResult:
    """REAL Public Domain burning fire & ember roar."""
    dur = max(0.8, float(duration))
    pitch_st = float(params.get("pitch_semitones", -2.0))
    raw = _load_cached(assets_dir / "fire_pd.ogg", pitch_semitones=pitch_st)
    clean = fft_filter(raw, hp_hz=55.0, lp_hz=6200.0, slope_oct=0.45)
    w0, w1 = find_loudest_window(clean, window_sec=min(dur, clean.shape[0] / SR), sr=SR, hop_sec=0.3)
    fire = clean[w0:w1].copy()
    if fire.shape[0] < int(round(dur * SR)):
        fire = np.resize(fire, (int(round(dur * SR)), 2))
    fire = stereo_widen_high(normalize_rms(fire, -23.0 + 4.0 * (intensity - 0.6)), split_hz=220.0, haas_ms=11.0, mix=0.45)
    out = apply_fade(fire, fade_in_ms=220.0, fade_out_ms=320.0)
    return out, 0.0, {"source_type": "cc0_organic", "asset": "fire_pd.ogg", "license": "Public Domain (Wikimedia Commons)"}


def storm_thunder_bed(assets_dir: Path, duration: float = 6.0, intensity: float = 0.72, **params: Any) -> LibResult:
    """REAL Public Domain storm thunder + CC0 howling wind bed."""
    dur = max(1.0, float(duration))
    raw_storm = _load_cached(assets_dir / "storm_thunderbolts_pd.ogg", pitch_semitones=-1.5)
    raw_storm = fft_filter(raw_storm, hp_hz=35.0, lp_hz=5200.0, slope_oct=0.45)
    w0, w1 = find_loudest_window(raw_storm, window_sec=min(dur, raw_storm.shape[0] / SR), sr=SR, hop_sec=1.0)
    storm = normalize_rms(raw_storm[w0:w1].copy(), -23.5 + 3.0 * (intensity - 0.7))

    raw_wind = _load_cached(assets_dir / "howling_wind_cc0.ogg", pitch_semitones=-2.5)
    raw_wind = fft_filter(raw_wind, hp_hz=70.0, lp_hz=2600.0, slope_oct=0.45)
    ww0, ww1 = find_loudest_window(raw_wind, window_sec=min(dur, raw_wind.shape[0] / SR), sr=SR, hop_sec=1.0)
    wind = normalize_rms(raw_wind[ww0:ww1].copy(), -25.0 + 3.0 * (intensity - 0.7))

    n_total = int(round(dur * SR))
    canvas = np.zeros((n_total, 2), dtype=np.float64)
    place(canvas, stereo_widen_high(storm, split_hz=180.0, haas_ms=14.0, mix=0.48), 0.0)
    place(canvas, stereo_widen_high(wind, split_hz=200.0, haas_ms=16.0, mix=0.52), 0.0, gain_db=-2.5)
    out = apply_fade(canvas, fade_in_ms=320.0, fade_out_ms=420.0)
    return out, 0.0, {
        "source_type": "cc0_organic",
        "asset": "storm_thunderbolts_pd.ogg + howling_wind_cc0.ogg",
        "license": "Public Domain + CC0 1.0 (Wikimedia Commons)",
    }


def deep_ocean_bed(assets_dir: Path, duration: float = 5.0, intensity: float = 0.65, **params: Any) -> LibResult:
    del assets_dir
    dur = max(0.8, float(duration))
    seed = int(params.get("seed", 301))
    n = int(round(dur * SR))
    t = np.linspace(0.0, dur, n, endpoint=False)

    ocean = make_noise(dur, color="brown", stereo=True, seed=seed)
    ocean = fft_filter(ocean, hp_hz=32.0, lp_hz=160.0, slope_oct=0.45)
    swell = 0.72 + 0.28 * np.sin(2.0 * np.pi * (t / 6.5) - 0.5)
    ocean = normalize_rms(ocean * swell[:, None], -27.5 + 3.0 * (intensity - 0.5))

    current = make_noise(dur, color="pink", stereo=True, seed=seed + 1)
    current = fft_filter(current, hp_hz=160.0, lp_hz=440.0, slope_oct=0.5)
    current *= (0.65 + 0.35 * np.sin(2.0 * np.pi * (t / 4.8) + 1.0))[:, None]
    current = normalize_rms(current, -36.5 + 2.0 * (intensity - 0.5))

    out = apply_fade(ocean + current, fade_in_ms=420.0, fade_out_ms=550.0)
    return out, 0.0, {"source_type": "dsp", "license": "procedural"}


def cinematic_whale_call(assets_dir: Path, duration: float = 5.2, intensity: float = 0.82, **params: Any) -> LibResult:
    """REAL CC0 humpback whale vocalization — NEVER fake sine synthesis."""
    asset_name = str(params.get("asset", "humpback_whale_cc0.ogg"))
    pitch_st = float(params.get("pitch_semitones", -2.0))
    lp_hz = float(params.get("lp_hz", 2150.0))

    raw = _load_cached(assets_dir / asset_name, pitch_semitones=pitch_st)
    clean = fft_filter(raw, hp_hz=38.0, lp_hz=lp_hz, slope_oct=0.45)
    win_dur = max(1.5, min(float(duration), clean.shape[0] / SR))
    w0, w1 = find_loudest_window(clean, window_sec=win_dur, sr=SR, hop_sec=0.25)
    whale = apply_fade(clean[w0:w1].copy(), fade_in_ms=450.0, fade_out_ms=700.0, curve=1.4)
    whale = normalize_rms(whale, -19.5 + 3.0 * (intensity - 0.7))

    verb = apply_sox_reverb(
        whale,
        reverberance=float(params.get("reverberance", 88.0)),
        hf_damping=82.0,
        room_scale=100.0,
        stereo_depth=100.0,
        pre_delay_ms=45.0,
        wet_only=True,
        tail_sec=1.6,
    )
    verb = fft_filter(verb, hp_hz=75.0, lp_hz=1750.0, slope_oct=0.5)

    canvas = np.zeros((max(whale.shape[0], verb.shape[0]), 2), dtype=np.float64)
    place(canvas, whale, 0.0, gain_db=-1.5)
    place(canvas, normalize_rms(verb, -23.5 + 2.5 * (intensity - 0.7)), 0.0)
    canvas = apply_fade(canvas, fade_in_ms=250.0, fade_out_ms=650.0)
    return canvas, 0.0, {
        "source_type": "cc0_organic",
        "asset": asset_name,
        "license": "CC0 1.0 / Public Domain (Wikimedia Commons)",
    }


# ---------------------------------------------------------------------------
# MOVEMENT / BUILDUPS
# ---------------------------------------------------------------------------

def vacuum_pull(assets_dir: Path, duration: float = 0.60, intensity: float = 0.88, **params: Any) -> LibResult:
    """Wide stereo reverse explosion + real howling wind pulling directly into silence."""
    dur = max(0.20, float(duration))
    seed = int(params.get("seed", 23))
    n = int(round(dur * SR))
    t = np.linspace(0.0, 1.0, n)

    raw_exp = _load_cached(assets_dir / "explosion_pd.ogg", pitch_semitones=-3.5)
    raw_exp = trim_leading_silence(raw_exp, threshold_db=-42.0, pad_ms=2.0)
    pk = find_peak_index(raw_exp, smooth_ms=3.0)
    rev_src = raw_exp[min(pk, max(0, raw_exp.shape[0] - n)) :][:n]
    if rev_src.shape[0] < n:
        rev_src = np.pad(rev_src, ((0, n - rev_src.shape[0]), (0, 0)))
    rev_exp = rev_src[::-1].copy()
    rev_exp = apply_sox_reverb(rev_exp, reverberance=82, hf_damping=42, room_scale=92, wet_only=True, tail_sec=0.3)[:n]
    rev_exp = sweep_filter(
        rev_exp,
        hp_curve=lambda u: 110.0 * (1.0 + 3.4 * u),
        lp_curve=lambda u: 900.0 + 5800.0 * (u ** 1.7),
    ) * (t ** 2.2)[:, None]
    rev_exp = stereo_widen_high(normalize_peak(rev_exp, -4.5 + 2.5 * (intensity - 0.8)), split_hz=180.0, haas_ms=13.0, mix=0.52)

    # Real howling wind reversed & swept upward for terrifying organic suction
    raw_wind = _load_cached(assets_dir / "howling_wind_cc0.ogg", pitch_semitones=1.0)
    ww0, ww1 = find_loudest_window(raw_wind, window_sec=dur, sr=SR, hop_sec=1.0)
    wind_suck = raw_wind[ww0:ww1][::-1].copy()
    if wind_suck.shape[0] < n:
        wind_suck = np.pad(wind_suck, ((0, n - wind_suck.shape[0]), (0, 0)))
    wind_suck = wind_suck[:n]
    wind_suck = sweep_filter(
        wind_suck,
        hp_curve=lambda u: 140.0 * (8.0 ** u),
        lp_curve=lambda u: 900.0 * (7.0 ** u),
    ) * (t ** 2.3)[:, None]
    wind_suck = normalize_peak(wind_suck, -6.5)

    suck = make_noise(dur, color="pink", stereo=True, seed=seed)
    suck = sweep_filter(
        suck,
        hp_curve=lambda u: 95.0 * (12.0 ** u),
        lp_curve=lambda u: 650.0 * (11.0 ** u),
    ) * (t ** 2.5)[:, None]
    suck = normalize_peak(suck, -8.5)

    out = apply_fade(rev_exp + wind_suck * 0.72 + suck * 0.65, fade_in_ms=25.0, fade_out_ms=2.0)
    return out, dur, {
        "source_type": "hybrid",
        "asset": "explosion_pd.ogg + howling_wind_cc0.ogg",
        "license": "Public Domain + CC0 1.0 + procedural",
    }


def aura_power_charge(assets_dir: Path, duration: float = 2.6, intensity: float = 0.90, **params: Any) -> LibResult:
    """Anime aura/energy charge: real roaring fire + howling wind + crackling + rising dirty sub."""
    dur = max(0.8, float(duration))
    n = int(round(dur * SR))
    t = np.linspace(0.0, 1.0, n)

    # 1) Real flame roar swelling up
    raw_fire = _load_cached(assets_dir / "fire_pd.ogg", pitch_semitones=-2.5)
    fw0, fw1 = find_loudest_window(raw_fire, window_sec=min(dur, raw_fire.shape[0] / SR), sr=SR, hop_sec=0.3)
    fire = raw_fire[fw0:fw1][:n]
    if fire.shape[0] < n:
        fire = np.resize(fire, (n, 2))
    fire = sweep_filter(
        fire,
        hp_curve=lambda u: 85.0 * (2.5 ** u),
        lp_curve=lambda u: 950.0 + 5800.0 * (u ** 1.6),
    ) * (0.18 + 0.82 * (t ** 1.9))[:, None]
    fire = stereo_widen_high(normalize_peak(fire, -5.0), split_hz=190.0, haas_ms=11.0, mix=0.45)

    # 2) Real howling wind spinning faster/brighter
    raw_wind = _load_cached(assets_dir / "howling_wind_cc0.ogg", pitch_semitones=-1.0)
    ww0, ww1 = find_loudest_window(raw_wind, window_sec=min(dur, raw_wind.shape[0] / SR), sr=SR, hop_sec=1.0)
    wind = raw_wind[ww0:ww1][:n]
    if wind.shape[0] < n:
        wind = np.resize(wind, (n, 2))
    wind = sweep_filter(
        wind,
        hp_curve=lambda u: 120.0 * (5.5 ** u),
        lp_curve=lambda u: 800.0 * (6.0 ** u),
    ) * (t ** 2.1)[:, None]
    wind = stereo_widen_high(normalize_peak(wind, -6.5), split_hz=240.0, haas_ms=14.0, mix=0.52)

    # 3) Real electric/fire crackle escalating toward peak
    raw_crack = _load_cached(assets_dir / "crack_debris_pd.ogg", pitch_semitones=2.0)
    raw_crack = fft_filter(raw_crack, hp_hz=1400.0, lp_hz=12000.0)
    cw0, cw1 = find_loudest_window(raw_crack, window_sec=min(dur, raw_crack.shape[0] / SR), sr=SR, hop_sec=0.5)
    crackle = raw_crack[cw0:cw1][:n]
    if crackle.shape[0] < n:
        crackle = np.resize(crackle, (n, 2))
    crackle *= (t ** 2.4)[:, None]
    crackle = normalize_peak(crackle, -8.5)

    # 4) Gritty rising dirty sub pulsing up (never a clean whistle!)
    tt = np.linspace(0.0, dur, n, endpoint=False)
    f_sub = 38.0 * ((96.0 / 38.0) ** (t ** 1.4))
    ph = 2.0 * np.pi * np.cumsum(f_sub) / SR
    pulse = 0.72 + 0.28 * np.sin(2.0 * np.pi * (4.0 + 12.0 * t) * tt)
    sub = koyama_overdrive(
        np.sin(ph) * (0.22 + 0.78 * (t ** 1.8)) * pulse,
        drive=6.0,
        asymmetry=0.18,
        grit_mix=0.22,
        sub_split_hz=64.0,
        upper_lp_hz=720.0,
    )
    sub = normalize_peak(sub, -4.0)

    out = apply_fade((fire * 0.85 + wind * 0.65 + crackle * 0.60 + sub * 0.88) * (0.72 + 0.30 * intensity), fade_in_ms=140.0, fade_out_ms=3.0)
    return out, dur, {
        "source_type": "hybrid",
        "asset": "fire_pd.ogg + howling_wind_cc0.ogg + crack_debris_pd.ogg",
        "license": "Public Domain + CC0 1.0 + procedural",
    }


def anime_whoosh(assets_dir: Path, duration: float = 0.28, intensity: float = 0.75, **params: Any) -> LibResult:
    del assets_dir
    dur = max(0.12, float(duration))
    pan_dir = str(params.get("pan_dir", "lr"))
    seed = int(params.get("seed", 202))
    n = int(round(dur * SR))
    t = np.linspace(0.0, 1.0, n)

    w = make_noise(dur, color="pink", stereo=True, seed=seed)
    w = sweep_filter(
        w,
        hp_curve=lambda u: 220.0 * (8.5 ** u),
        lp_curve=lambda u: 1600.0 * (6.2 ** u),
    )
    if pan_dir == "lr":
        w[:, 0] *= np.cos(0.5 * np.pi * t)
        w[:, 1] *= np.sin(0.5 * np.pi * t)
    elif pan_dir == "rl":
        w[:, 0] *= np.sin(0.5 * np.pi * t)
        w[:, 1] *= np.cos(0.5 * np.pi * t)
    w *= (np.sin(np.pi * t) ** 0.82)[:, None]
    out = apply_fade(normalize_peak(w, -6.0 + 3.0 * (intensity - 0.75)), fade_in_ms=6.0, fade_out_ms=4.0)
    pk_off = find_peak_index(out, smooth_ms=5.0) / SR
    return out, pk_off, {"source_type": "dsp", "license": "procedural"}


def soft_editorial_whoosh(assets_dir: Path, duration: float = 0.36, intensity: float = 0.45, **params: Any) -> LibResult:
    del assets_dir
    dur = max(0.18, float(duration))
    seed = int(params.get("seed", 212))
    n = int(round(dur * SR))
    t = np.linspace(0.0, 1.0, n)

    w = make_noise(dur, color="brown", stereo=True, seed=seed)
    w = sweep_filter(
        w,
        hp_curve=lambda u: 140.0 + 320.0 * u,
        lp_curve=lambda u: 680.0 + 1800.0 * np.sin(np.pi * u),
    )
    w *= (np.sin(np.pi * t) ** 1.4)[:, None]
    out = apply_fade(normalize_peak(w, -14.0 + 4.0 * (intensity - 0.45)), fade_in_ms=16.0, fade_out_ms=20.0)
    return out, dur * 0.5, {"source_type": "dsp", "license": "procedural"}


def gritty_riser(assets_dir: Path, duration: float = 1.6, intensity: float = 0.75, **params: Any) -> LibResult:
    """Textured air + real howling wind + gritty pulsing rumble (never a clean whistle!)."""
    dur = max(0.4, float(duration))
    seed = int(params.get("seed", 311))
    n = int(round(dur * SR))
    t = np.linspace(0.0, 1.0, n)

    air = make_noise(dur, color="pink", stereo=True, seed=seed)
    air = sweep_filter(
        air,
        hp_curve=lambda u: 140.0 * (9.0 ** u),
        lp_curve=lambda u: 520.0 * (10.0 ** u),
    )

    raw_wind = _load_cached(assets_dir / "howling_wind_cc0.ogg", pitch_semitones=-1.5)
    ww0, ww1 = find_loudest_window(raw_wind, window_sec=min(dur, raw_wind.shape[0] / SR), sr=SR, hop_sec=1.0)
    wind = raw_wind[ww0:ww1][:n]
    if wind.shape[0] < n:
        wind = np.resize(wind, (n, 2))
    wind = fft_filter(wind, hp_hz=120.0, lp_hz=3200.0) * (t ** 2.0)[:, None]

    r = make_noise(dur, color="brown", stereo=True, seed=seed + 1)
    r = fft_filter(r, hp_hz=42.0, lp_hz=260.0)
    r = koyama_overdrive(r, drive=4.5, asymmetry=0.14, grit_mix=0.22, sub_split_hz=62.0, upper_lp_hz=650.0)
    r_env = (t ** 2.1) * (0.78 + 0.22 * np.sin(2.0 * np.pi * (3.0 + 9.0 * t) * t))

    out = air * (t ** 2.3)[:, None] * 0.62 + normalize_peak(wind, -7.5) * 0.58 + normalize_peak(r, -7.5) * r_env[:, None] * 0.62
    out = stereo_widen_high(normalize_peak(out, -5.5 + 3.0 * (intensity - 0.7)), split_hz=160.0, haas_ms=11.0, mix=0.45)
    out = apply_fade(out, fade_in_ms=60.0, fade_out_ms=3.0)
    return out, dur, {
        "source_type": "hybrid",
        "asset": "howling_wind_cc0.ogg",
        "license": "CC0 1.0 + procedural",
    }


def time_warp_dive(assets_dir: Path, duration: float = 0.62, intensity: float = 0.85, **params: Any) -> LibResult:
    """JoJo-style dimensional dirty bass/metallic pitch dive."""
    del assets_dir
    dur = max(0.30, float(duration))
    n = int(round(dur * SR))
    t = np.linspace(0.0, dur, n, endpoint=False)
    u = t / dur

    f_main = 250.0 * ((30.0 / 250.0) ** (u ** 0.70))
    ph1 = 2.0 * np.pi * np.cumsum(f_main) / SR
    ph2 = 2.0 * np.pi * np.cumsum(f_main * 1.036) / SR
    ph3 = 2.0 * np.pi * np.cumsum(f_main * 1.498) / SR
    f_ring = 410.0 * ((52.0 / 410.0) ** (u ** 0.82))
    ph_ring = 2.0 * np.pi * np.cumsum(f_ring) / SR
    sig = (np.sin(ph1) * 0.52 + np.sin(ph2) * 0.30 + np.sin(ph3) * 0.22) * (0.62 + 0.38 * np.sin(ph_ring))
    env = (1.0 - np.exp(-t / 0.015)) * (0.48 + 0.52 * (u ** 1.1))
    dirty = koyama_overdrive(sig * env, drive=8.0, asymmetry=0.22, grit_mix=0.28, sub_split_hz=60.0, upper_lp_hz=2100.0)
    dirty = stereo_widen_high(normalize_peak(dirty, -1.8 + 2.0 * (intensity - 0.85)), split_hz=125.0, haas_ms=14.0, mix=0.50)

    shimmer = make_noise(dur, color="white", stereo=True, seed=int(params.get("seed", 71)))
    shimmer = sweep_filter(
        shimmer,
        hp_curve=lambda s: 2400.0 * ((220.0 / 2400.0) ** s),
        lp_curve=lambda s: 7800.0 * ((520.0 / 7800.0) ** s),
    ) * (u ** 1.4)[:, None]
    out = apply_fade(dirty + normalize_peak(shimmer, -11.5), fade_in_ms=10.0, fade_out_ms=3.0)
    return out, dur, {"source_type": "dsp", "license": "procedural"}


# ---------------------------------------------------------------------------
# IMPACT (multi-layered real organic textures + Koyama overdrive)
# ---------------------------------------------------------------------------

# koyama_explosion, koyama_sub_slam and razor_flash_cut are building blocks only (showcase, dark_reverb_tail): not selectable cues.
def koyama_explosion(assets_dir: Path, duration: float = 4.6, intensity: float = 0.96, **params: Any) -> LibResult:
    """v2 Inferno Explosion: crack + real crack_debris + real PD explosion + real thunder + real fire + rock rubble + Koyama sub drop."""
    pitch_st = float(params.get("pitch_semitones", -3.5))
    drive = float(params.get("drive", 9.0))
    lead_pad = 0.10

    raw_exp = _load_cached(assets_dir / "explosion_pd.ogg", pitch_semitones=pitch_st)
    raw_exp = trim_leading_silence(raw_exp, threshold_db=-42.0, pad_ms=2.0)
    raw_exp = fft_filter(raw_exp, hp_hz=28.0, lp_hz=12000.0)
    exp_pk = find_peak_index(raw_exp, smooth_ms=3.0) / SR

    total_dur = max(3.6, float(duration))
    canvas = np.zeros((int(round((total_dur + lead_pad) * SR)), 2), dtype=np.float64)
    hit = lead_pad

    # A) Razor transient crack + real organic fracture transient
    place(canvas, _transient_crack(dur_sec=0.06, seed=int(params.get("seed", 103))), hit, gain_db=-0.8)
    raw_crack = _load_cached(assets_dir / "crack_debris_pd.ogg", pitch_semitones=-2.0)
    snap, snap_pk = _best_transient_slice(raw_crack, dur_sec=0.75, pre_sec=0.02, hp_hz=300.0)
    snap = apply_fade(normalize_peak(fft_filter(snap, hp_hz=350.0, lp_hz=9000.0), -3.5), fade_in_ms=2.0, fade_out_ms=140.0)
    place(canvas, snap, hit - snap_pk, gain_db=-2.5)

    # B) Real Public Domain explosion core peak-aligned to hit
    place(canvas, normalize_peak(raw_exp, -1.0), hit - exp_pk, gain_db=-0.8)

    # C) Real thunderbolt shockwave rumble (deep seismic weight!)
    raw_thunder = _load_cached(assets_dir / "storm_thunderbolts_pd.ogg", pitch_semitones=-3.0)
    tb, tb_pk = _best_transient_slice(raw_thunder, dur_sec=3.6, pre_sec=0.04, hp_hz=30.0)
    tb = fft_filter(tb, hp_hz=32.0, lp_hz=2800.0)
    tb = apply_fade(stereo_widen_high(normalize_peak(tb, -2.5), split_hz=150.0, haas_ms=14.0, mix=0.45), fade_in_ms=4.0, fade_out_ms=550.0)
    place(canvas, tb, hit - tb_pk + 0.015, gain_db=-2.0)

    # D) Koyama overdriven sub-bass drop
    drop_dur = min(total_dur - 0.1, 2.8)
    n_drop = int(round(drop_dur * SR))
    td = np.linspace(0.0, drop_dur, n_drop, endpoint=False)
    drop_sine = multi_stage_pitch_sweep(
        [
            (0.095, 150.0, 48.0, 0.45),
            (1.150, 48.0, 27.0, 0.85),
            (max(0.1, drop_dur - 1.245), 27.0, 22.5, 1.0),
        ]
    )[:n_drop]
    drop_env = (1.0 - np.exp(-td / 0.002)) * np.exp(-td / 0.98)
    grit_env = np.exp(-td / 0.30)
    sub_driven = koyama_overdrive(drop_sine * drop_env, drive=drive, asymmetry=0.24, grit_mix=0.28, sub_split_hz=64.0, upper_lp_hz=1400.0)
    sub_clean = fft_filter(drop_sine * drop_env, hp_hz=20.0, lp_hz=68.0)
    koyama_drop = stereo_widen_high(normalize_peak(sub_clean * 0.56 + sub_driven * (0.65 + 0.35 * grit_env[:, None]), -1.0), split_hz=110.0, haas_ms=9.0, mix=0.30)
    place(canvas, apply_fade(koyama_drop, fade_in_ms=0.5, fade_out_ms=260.0), hit)

    # E) Real burning fire roar bursting outward after impact
    raw_fire = _load_cached(assets_dir / "fire_pd.ogg", pitch_semitones=-2.5)
    fw0, fw1 = find_loudest_window(raw_fire, window_sec=min(3.4, raw_fire.shape[0] / SR), sr=SR, hop_sec=0.3)
    fire_tail = fft_filter(raw_fire[fw0:fw1].copy(), hp_hz=85.0, lp_hz=5600.0)
    tf = np.linspace(0.0, 1.0, fire_tail.shape[0])
    fire_tail *= (np.exp(-tf * 2.1))[:, None]
    fire_tail = stereo_widen_high(normalize_peak(fire_tail, -5.5), split_hz=220.0, haas_ms=12.0, mix=0.45)
    place(canvas, apply_fade(fire_tail, fade_in_ms=12.0, fade_out_ms=420.0), hit + 0.05)

    # F) Real pitched-down rock & rubble debris raining down!
    raw_rock = _load_cached(assets_dir / "rock_debris_pd.ogg", pitch_semitones=-4.0)
    rk, rk_pk = _best_transient_slice(raw_rock, dur_sec=2.9, pre_sec=0.02, hp_hz=90.0)
    rk = fft_filter(rk, hp_hz=110.0, lp_hz=4400.0)
    tr = np.linspace(0.0, 1.0, rk.shape[0])
    rk *= (np.exp(-tr * 1.9))[:, None]
    place(canvas, apply_fade(normalize_peak(rk, -7.5), fade_in_ms=14.0, fade_out_ms=450.0), hit + 0.14 - min(0.02, rk_pk))

    scale = 0.72 + 0.30 * intensity
    canvas = apply_fade(canvas * scale, fade_in_ms=2.0, fade_out_ms=360.0)
    return canvas, hit, {
        "source_type": "hybrid",
        "asset": "explosion_pd.ogg + storm_thunderbolts_pd.ogg + fire_pd.ogg + rock_debris_pd.ogg + crack_debris_pd.ogg",
        "license": "Public Domain (Wikimedia Commons) + procedural",
    }


def earth_shatter_impact(assets_dir: Path, duration: float = 4.2, intensity: float = 0.94, **params: Any) -> LibResult:
    """Massive anime ground-break: pitched-down rock avalanche + fracture crack + thunder + Koyama sub drop."""
    total_dur = max(2.8, float(duration))
    lead = 0.08
    canvas = np.zeros((int(round((total_dur + lead) * SR)), 2), dtype=np.float64)
    hit = lead

    # Real fracture snap right on impact
    raw_crack = _load_cached(assets_dir / "crack_debris_pd.ogg", pitch_semitones=-3.5)
    snap, snap_pk = _best_transient_slice(raw_crack, dur_sec=1.2, pre_sec=0.03, hp_hz=140.0)
    snap = apply_fade(normalize_peak(fft_filter(snap, hp_hz=160.0, lp_hz=7200.0), -1.8), fade_in_ms=2.0, fade_out_ms=180.0)
    place(canvas, snap, hit - snap_pk)

    # Colossal pitched-down rock & rubble collapse (-5 semitones!)
    raw_rock = _load_cached(assets_dir / "rock_debris_pd.ogg", pitch_semitones=-5.0)
    rk, rk_pk = _best_transient_slice(raw_rock, dur_sec=min(3.8, total_dur), pre_sec=0.03, hp_hz=45.0)
    rk = fft_filter(rk, hp_hz=55.0, lp_hz=4600.0)
    tr = np.linspace(0.0, 1.0, rk.shape[0])
    rk *= np.exp(-tr * 1.45)[:, None]
    place(canvas, apply_fade(stereo_widen_high(normalize_peak(rk, -2.5), split_hz=160.0, haas_ms=13.0, mix=0.45), fade_in_ms=4.0, fade_out_ms=420.0), hit - min(0.03, rk_pk))

    # Deep thunder roll underneath
    raw_thunder = _load_cached(assets_dir / "storm_thunderbolts_pd.ogg", pitch_semitones=-4.0)
    tb, tb_pk = _best_transient_slice(raw_thunder, dur_sec=min(3.6, total_dur), pre_sec=0.04, hp_hz=28.0)
    tb = fft_filter(tb, hp_hz=28.0, lp_hz=1600.0)
    place(canvas, apply_fade(normalize_peak(tb, -3.5), fade_in_ms=5.0, fade_out_ms=500.0), hit - tb_pk)

    # Heavy seismic Koyama sub drop
    drop_dur = min(2.4, total_dur - 0.1)
    nd = int(round(drop_dur * SR))
    td = np.linspace(0.0, drop_dur, nd, endpoint=False)
    wave = multi_stage_pitch_sweep([(0.09, 132.0, 40.0, 0.44), (1.1, 40.0, 25.5, 0.85), (max(0.1, drop_dur - 1.19), 25.5, 21.0, 1.0)])[:nd]
    env = (1.0 - np.exp(-td / 0.002)) * np.exp(-td / 0.88)
    sub = koyama_overdrive(wave * env, drive=8.2, asymmetry=0.20, grit_mix=0.22, sub_split_hz=62.0, upper_lp_hz=1100.0)
    place(canvas, apply_fade(normalize_peak(sub, -1.0), fade_in_ms=0.5, fade_out_ms=260.0), hit)

    place(canvas, _transient_crack(dur_sec=0.05, brightness_hz=7200.0, seed=int(params.get("seed", 404))), hit, gain_db=-2.2)

    out = apply_fade(canvas * (0.72 + 0.30 * intensity), fade_in_ms=2.0, fade_out_ms=340.0)
    return out, hit, {
        "source_type": "hybrid",
        "asset": "rock_debris_pd.ogg + crack_debris_pd.ogg + storm_thunderbolts_pd.ogg",
        "license": "Public Domain (Wikimedia Commons) + procedural",
    }


def anime_shock_punch(assets_dir: Path, duration: float = 2.6, intensity: float = 0.94, **params: Any) -> LibResult:
    """One Punch Man / JoJo heavy punch: crack/bone snap + 170->30 Hz chest cannon + thunder shock tail."""
    dur = max(1.6, float(duration))
    lead = 0.06
    canvas = np.zeros((int(round((dur + lead) * SR)), 2), dtype=np.float64)
    hit = lead

    # Real sharp bone/wood snap for physical impact texture
    raw_crack = _load_cached(assets_dir / "crack_debris_pd.ogg", pitch_semitones=-1.5)
    snap, snap_pk = _best_transient_slice(raw_crack, dur_sec=0.55, pre_sec=0.015, hp_hz=200.0)
    snap = apply_fade(normalize_peak(fft_filter(snap, hp_hz=220.0, lp_hz=9500.0), -1.5), fade_in_ms=1.5, fade_out_ms=120.0)
    place(canvas, snap, hit - snap_pk)

    # Massive chest cannon sub drop (170 -> 30 Hz)
    nd = int(round(min(1.8, dur - 0.1) * SR))
    td = np.linspace(0.0, nd / SR, nd, endpoint=False)
    wave = multi_stage_pitch_sweep([(0.065, 172.0, 52.0, 0.38), (0.55, 52.0, 30.0, 0.78), (max(0.1, nd / SR - 0.615), 30.0, 24.0, 1.0)])[:nd]
    env = (1.0 - np.exp(-td / 0.0018)) * np.exp(-td / 0.48)
    punch = koyama_overdrive(wave * env, drive=9.4, asymmetry=0.26, grit_mix=0.28, sub_split_hz=66.0, upper_lp_hz=1500.0)
    place(canvas, apply_fade(normalize_peak(punch, -0.8), fade_in_ms=0.4, fade_out_ms=180.0), hit)

    # Tight thunder shock tail (real atmospheric boom after punch!)
    raw_thunder = _load_cached(assets_dir / "storm_thunderbolts_pd.ogg", pitch_semitones=-2.5)
    tb, tb_pk = _best_transient_slice(raw_thunder, dur_sec=min(2.2, dur), pre_sec=0.03, hp_hz=38.0)
    tb = fft_filter(tb, hp_hz=45.0, lp_hz=2600.0)
    place(canvas, apply_fade(stereo_widen_high(normalize_peak(tb, -5.0), split_hz=160.0, haas_ms=12.0, mix=0.45), fade_in_ms=5.0, fade_out_ms=420.0), hit - tb_pk + 0.02)

    place(canvas, _transient_crack(dur_sec=0.045, brightness_hz=10500.0, seed=int(params.get("seed", 505))), hit, gain_db=-0.5)

    out = apply_fade(canvas * (0.72 + 0.30 * intensity), fade_in_ms=1.5, fade_out_ms=260.0)
    return out, hit, {
        "source_type": "hybrid",
        "asset": "crack_debris_pd.ogg + storm_thunderbolts_pd.ogg",
        "license": "Public Domain (Wikimedia Commons) + procedural",
    }


def koyama_sub_slam(assets_dir: Path, duration: float = 1.95, intensity: float = 0.88, **params: Any) -> LibResult:
    """Heavy distorted anime sub-bass slam (JoJo freeze slam / delayed cut drop)."""
    del assets_dir
    dur = max(0.8, float(duration))
    drive = float(params.get("drive", 7.0))
    f_start = float(params.get("f_start", 118.0))
    n = int(round(dur * SR))
    t = np.linspace(0.0, dur, n, endpoint=False)

    wave = multi_stage_pitch_sweep(
        [
            (0.080, f_start, 44.0, 0.42),
            (min(0.95, dur * 0.5), 44.0, 27.5, 0.88),
            (max(0.05, dur - 0.080 - min(0.95, dur * 0.5)), 27.5, 22.5, 1.0),
        ]
    )[:n]
    env = (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / 0.65)
    dirty = koyama_overdrive(wave * env, drive=drive, asymmetry=0.18, grit_mix=0.18, sub_split_hz=62.0, upper_lp_hz=920.0)

    thud = make_noise(0.18, color="brown", stereo=True, seed=int(params.get("seed", 210)))
    thud = fft_filter(thud, hp_hz=40.0, lp_hz=280.0) * np.exp(-np.linspace(0.0, 0.18, int(round(0.18 * SR))) / 0.055)[:, None]
    lock = fft_filter(_transient_crack(dur_sec=0.04, brightness_hz=7200.0, seed=77), hp_hz=480.0, lp_hz=6800.0)

    canvas = np.zeros((n, 2), dtype=np.float64)
    place(canvas, normalize_peak(dirty, -1.0), 0.0)
    place(canvas, normalize_peak(thud, -6.0), 0.0)
    place(canvas, lock, 0.0, gain_db=-4.5)
    canvas = apply_fade(canvas * (0.68 + 0.34 * intensity), fade_in_ms=0.4, fade_out_ms=220.0)
    return canvas, 0.002, {"source_type": "dsp", "license": "procedural"}


def razor_flash_cut(assets_dir: Path, duration: float = 1.15, intensity: float = 0.88, **params: Any) -> LibResult:
    """v2 Real-Steel Flash Cut: genuine CC0 StarNinjas sword steel layered with icy shimmer."""
    blade, hit, meta = real_sword_clash(
        assets_dir,
        duration=duration,
        intensity=intensity,
        character=str(params.get("character", "D-abarti")),
        with_swing=False,
        idx_a=int(params.get("idx_a", 6)),
        idx_b=int(params.get("idx_b", 9)),
        seed=int(params.get("seed", 205)),
    )
    # Add restrained icy high sheen strictly as secondary harmonic accent
    n = blade.shape[0]
    t = np.linspace(0.0, n / SR, n, endpoint=False)
    sheen = (np.sin(2.0 * np.pi * 4120.0 * t) * 0.5 + np.sin(2.0 * np.pi * 5890.0 * t) * 0.5) * np.exp(-t / 0.16)
    sheen_s = normalize_peak(np.column_stack((sheen, sheen * 0.94)), -16.5)
    out = apply_fade(blade + sheen_s, fade_in_ms=0.2, fade_out_ms=160.0)
    return out, hit, meta


def cinematic_braam_hit(assets_dir: Path, duration: float = 3.2, intensity: float = 0.88, **params: Any) -> LibResult:
    """Dark brassy cinematic braam layered with real thunderbolt roll."""
    dur = max(1.2, float(duration))
    f0 = float(params.get("f0_hz", 55.0))
    n = int(round(dur * SR))
    t = np.linspace(0.0, dur, n, endpoint=False)
    sig = np.zeros((n, 2), dtype=np.float64)
    for det, pan_l, pan_r in [(-0.14, 0.8, 0.4), (0.0, 0.7, 0.7), (0.14, 0.4, 0.8)]:
        f = f0 * (2.0 ** (det / 12.0))
        wave = (
            np.sin(2.0 * np.pi * f * t) * 0.55
            + np.sin(2.0 * np.pi * f * 2.0 * t) * 0.32
            + np.sin(2.0 * np.pi * f * 3.0 * t) * 0.20
            + np.sin(2.0 * np.pi * f * 4.0 * t) * 0.10
        )
        sig[:, 0] += wave * pan_l
        sig[:, 1] += wave * pan_r
    env = (1.0 - np.exp(-t / 0.045)) * np.exp(-t / (dur * 0.52))
    dirty = koyama_overdrive(sig * env[:, None], drive=5.8, asymmetry=0.14, grit_mix=0.12, sub_split_hz=70.0, upper_lp_hz=1200.0)
    dirty = sweep_filter(dirty, lp_curve=lambda u: 320.0 + 1950.0 * np.exp(-2.6 * u))

    # Layer real deep thunder rumble behind the brass hit
    raw_thunder = _load_cached(assets_dir / "storm_thunderbolts_pd.ogg", pitch_semitones=-2.5)
    tb, tb_pk = _best_transient_slice(raw_thunder, dur_sec=dur, pre_sec=0.04, hp_hz=32.0)
    tb = fft_filter(tb, hp_hz=35.0, lp_hz=2200.0)
    canvas = np.zeros((n, 2), dtype=np.float64)
    place(canvas, normalize_peak(dirty, -1.5), 0.0)
    place(canvas, stereo_widen_high(normalize_peak(tb, -5.0), split_hz=160.0, haas_ms=14.0, mix=0.45), 0.04 - min(0.04, tb_pk))
    out = apply_fade(canvas * (0.68 + 0.34 * intensity), fade_in_ms=10.0, fade_out_ms=380.0)
    return out, 0.045, {
        "source_type": "hybrid",
        "asset": "storm_thunderbolts_pd.ogg",
        "license": "Public Domain + procedural",
    }


def subtle_accent_thump(assets_dir: Path, duration: float = 0.55, intensity: float = 0.5, **params: Any) -> LibResult:
    del assets_dir, params
    dur = max(0.25, float(duration))
    n = int(round(dur * SR))
    t = np.linspace(0.0, dur, n, endpoint=False)
    body = pitch_sweep_sine(dur, 88.0, 38.0, curve=0.55) * np.exp(-t / 0.14)
    body = fft_filter(body, hp_hz=28.0, lp_hz=220.0)
    out = apply_fade(normalize_peak(body, -6.0 + 4.0 * (intensity - 0.5)), fade_in_ms=3.0, fade_out_ms=90.0)
    return out, 0.005, {"source_type": "dsp", "license": "procedural"}


# ---------------------------------------------------------------------------
# TAIL
# ---------------------------------------------------------------------------

def dark_reverb_tail(assets_dir: Path, duration: float = 2.6, intensity: float = 0.7, **params: Any) -> LibResult:
    tail_src = str(params.get("from", "explosion"))
    if tail_src == "explosion":
        raw = _load_cached(assets_dir / "explosion_pd.ogg", pitch_semitones=-3.5)
        raw = trim_leading_silence(raw, threshold_db=-42.0, pad_ms=2.0)
        seed_sig = normalize_peak(raw, -2.0)
    elif tail_src == "blade":
        seed_sig, _, _ = razor_flash_cut(assets_dir, duration=0.8, intensity=intensity)
    else:
        seed_sig, _, _ = koyama_sub_slam(assets_dir, duration=0.9, intensity=intensity)

    hp_hz = float(params.get("hp_hz", 120.0))
    lp_hz = float(params.get("lp_hz", 5200.0))
    verb = apply_sox_reverb(
        seed_sig,
        reverberance=float(params.get("reverberance", 86.0)),
        hf_damping=float(params.get("hf_damping", 60.0)),
        room_scale=float(params.get("room_scale", 95.0)),
        pre_delay_ms=20.0,
        wet_only=True,
        tail_sec=max(1.0, float(duration)),
    )
    verb = fft_filter(verb, hp_hz=hp_hz, lp_hz=lp_hz)
    verb = apply_fade(normalize_peak(verb, -8.5 + 3.0 * (intensity - 0.7)), fade_in_ms=15.0, fade_out_ms=350.0)
    return verb, 0.0, {
        "source_type": "hybrid" if tail_src in ("explosion", "blade") else "dsp",
        "license": "Public Domain / CC0 + SoX reverb" if tail_src in ("explosion", "blade") else "SoX reverb",
    }


GENERATORS: Dict[str, Callable[..., LibResult]] = {
    # ambience
    "fire_embers_bed": fire_embers_bed,
    "storm_thunder_bed": storm_thunder_bed,
    "deep_ocean_bed": deep_ocean_bed,
    "cinematic_whale_call": cinematic_whale_call,
    # movement / buildups
    "vacuum_pull": vacuum_pull,
    "aura_power_charge": aura_power_charge,
    "anime_whoosh": anime_whoosh,
    "soft_editorial_whoosh": soft_editorial_whoosh,
    "gritty_riser": gritty_riser,
    "time_warp_dive": time_warp_dive,
    "sword_swing": sword_swing,
    # impact
    "earth_shatter_impact": earth_shatter_impact,
    "anime_shock_punch": anime_shock_punch,
    "cinematic_braam_hit": cinematic_braam_hit,
    "subtle_accent_thump": subtle_accent_thump,
    "sword_clash": sword_clash,
    "sword_lock": sword_lock,
    "real_sword_clash": real_sword_clash,
    "real_sword_duel": real_sword_duel,
    # tail
    "dark_reverb_tail": dark_reverb_tail,
    # the big pack (pack.py, pack_real.py)
    **PACK_GENERATORS,
}
