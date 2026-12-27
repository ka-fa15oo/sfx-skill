#!/usr/bin/env python3
"""Generate 6 studio-grade v2 hybrid SFX showcase WAVs using real CC0/PD textures."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.dsp import SR, apply_fade, cut_with_microfade, db_to_lin, normalize_rms, place, save_wav, sweep_filter
from engine.library import (
    anime_shock_punch,
    anime_whoosh,
    aura_power_charge,
    cinematic_braam_hit,
    cinematic_whale_call,
    dark_reverb_tail,
    deep_ocean_bed,
    earth_shatter_impact,
    fire_embers_bed,
    gritty_riser,
    koyama_explosion,
    real_sword_duel,
    storm_thunder_bed,
    vacuum_pull,
)
from engine.measure import measure_wav, save_report


def track_01_fire_force_v2(assets_dir: Path) -> np.ndarray:
    """Real fire bed -> real wind/explosion vacuum -> 105ms hit-stop -> v2 Inferno -> muffled recovery."""
    dur = 7.6
    canvas = np.zeros((int(round(dur * SR)), 2), dtype=np.float64)
    hit_t = 2.05
    sil_start = hit_t - 0.105

    fire, _, _ = fire_embers_bed(assets_dir, duration=2.05, intensity=0.62)
    place(canvas, fire, 0.0, gain_db=-2.0)

    vac, vac_pk, _ = vacuum_pull(assets_dir, duration=0.65, intensity=0.92)
    place(canvas, vac, sil_start - vac_pk, gain_db=-0.5)

    canvas = cut_with_microfade(canvas, sil_start, hit_t, fade_ms=2.0)

    exp, exp_pk, _ = koyama_explosion(assets_dir, duration=4.9, intensity=0.98)
    place(canvas, exp, hit_t - exp_pk)

    tail, _, _ = dark_reverb_tail(assets_dir, duration=2.8, intensity=0.82, **{"from": "explosion", "reverberance": 88.0})
    place(canvas, tail, hit_t + 0.02, gain_db=-2.5)

    canvas = cut_with_microfade(canvas, sil_start, max(sil_start, hit_t - 0.002), fade_ms=1.5)

    # Brief post-impact muffled shock opening back up (2.55 -> 6.5s)
    s0, s1 = int(2.55 * SR), int(6.50 * SR)
    seg = canvas[s0:s1]
    muf = sweep_filter(seg, lp_curve=lambda u: 450.0 + 9500.0 * (np.clip((u - 0.12) / 0.88, 0.0, 1.0) ** 2.0))
    env = np.ones(seg.shape[0])
    xf = int(0.18 * SR)
    env[:xf] = np.linspace(0.0, 1.0, xf)
    env[-xf:] = np.linspace(1.0, 0.0, xf)
    canvas[s0:s1] = seg * (1.0 - env[:, None]) + muf * env[:, None]

    return apply_fade(canvas, fade_in_ms=30.0, fade_out_ms=380.0)


def track_02_aura_to_earth_shatter(assets_dir: Path) -> np.ndarray:
    """Real fire + wind + crackle aura charge -> 95ms silence -> colossal rock/thunder earth shatter."""
    dur = 7.6
    canvas = np.zeros((int(round(dur * SR)), 2), dtype=np.float64)
    hit_t = 2.95
    sil_start = hit_t - 0.095

    charge, c_pk, _ = aura_power_charge(assets_dir, duration=2.75, intensity=0.92)
    place(canvas, charge, sil_start - c_pk)

    canvas = cut_with_microfade(canvas, sil_start, hit_t, fade_ms=2.0)

    shatter, s_pk, _ = earth_shatter_impact(assets_dir, duration=4.4, intensity=0.96)
    place(canvas, shatter, hit_t - s_pk)
    canvas = cut_with_microfade(canvas, sil_start, max(sil_start, hit_t - 0.002), fade_ms=1.5)

    return apply_fade(canvas, fade_in_ms=25.0, fade_out_ms=380.0)


def track_03_real_steel_duel(assets_dir: Path) -> np.ndarray:
    """Approved real CC0 StarNinjas sword duel (D-abarti character: flurry -> lock -> breath -> finisher)."""
    duel, _, _ = real_sword_duel(assets_dir, duration=8.6, intensity=0.95, character="D-abarti", seed=7)
    return duel


def track_04_anime_shock_punch(assets_dir: Path) -> np.ndarray:
    """Fast stereo whoosh -> 65ms hit-stop -> real fracture crack + 170->30 Hz chest cannon + thunder shock."""
    dur = 5.4
    canvas = np.zeros((int(round(dur * SR)), 2), dtype=np.float64)
    hit_t = 1.45
    sil_start = hit_t - 0.065

    bed, _, _ = storm_thunder_bed(assets_dir, duration=1.45, intensity=0.45)
    place(canvas, bed, 0.0, gain_db=-7.5)

    w, w_pk, _ = anime_whoosh(assets_dir, duration=0.28, intensity=0.90, pan_dir="lr")
    place(canvas, w, sil_start - w_pk - 0.04, gain_db=0.5)

    canvas = cut_with_microfade(canvas, sil_start, hit_t, fade_ms=1.8)

    punch, p_pk, _ = anime_shock_punch(assets_dir, duration=3.2, intensity=0.98)
    place(canvas, punch, hit_t - p_pk)
    canvas = cut_with_microfade(canvas, sil_start, max(sil_start, hit_t - 0.002), fade_ms=1.5)

    return apply_fade(canvas, fade_in_ms=20.0, fade_out_ms=340.0)


def track_05_storm_suspense_reveal(assets_dir: Path) -> np.ndarray:
    """Real storm & howling wind -> gritty riser -> 80ms vacuum break -> dark braam + real thunder roll."""
    dur = 8.0
    canvas = np.zeros((int(round(dur * SR)), 2), dtype=np.float64)
    hit_t = 3.55
    sil_start = hit_t - 0.080

    storm, _, _ = storm_thunder_bed(assets_dir, duration=dur, intensity=0.62)
    place(canvas, storm, 0.0, gain_db=-5.5)

    riser, r_pk, _ = gritty_riser(assets_dir, duration=1.85, intensity=0.82)
    place(canvas, riser, sil_start - r_pk)

    canvas = cut_with_microfade(canvas, sil_start, hit_t, fade_ms=2.0)

    braam, b_pk, _ = cinematic_braam_hit(assets_dir, duration=3.8, intensity=0.95, f0_hz=55.0)
    place(canvas, braam, hit_t - b_pk)
    canvas = cut_with_microfade(canvas, sil_start, max(sil_start, hit_t - 0.002), fade_ms=1.5)

    return apply_fade(canvas, fade_in_ms=120.0, fade_out_ms=480.0)


def track_06_deep_ocean_whale_v2(assets_dir: Path) -> np.ndarray:
    """Dual real humpback whales: CC0 primary call + distant PD NPS answering call + deep ocean pressure."""
    dur = 8.2
    canvas = np.zeros((int(round(dur * SR)), 2), dtype=np.float64)

    ocean, _, _ = deep_ocean_bed(assets_dir, duration=dur, intensity=0.70)
    place(canvas, ocean, 0.0, gain_db=-0.5)

    # Primary real CC0 humpback whale (colossal deep -2 semitones)
    w1, _, _ = cinematic_whale_call(
        assets_dir,
        duration=4.8,
        intensity=0.84,
        asset="humpback_whale_cc0.ogg",
        pitch_semitones=-2.0,
        lp_hz=2100.0,
        reverberance=88.0,
    )
    place(canvas, w1, 0.45, gain_db=0.0)

    # Distant answering real Public Domain NPS Glacier Bay whale (softer, deeper reverb!)
    w2, _, _ = cinematic_whale_call(
        assets_dir,
        duration=3.8,
        intensity=0.70,
        asset="humpback_whale_nps_pd.ogg",
        pitch_semitones=-3.0,
        lp_hz=1550.0,
        reverberance=95.0,
    )
    place(canvas, w2, 3.65, gain_db=-4.5)

    return apply_fade(canvas, fade_in_ms=250.0, fade_out_ms=520.0)


TRACKS: Dict[str, Callable[[Path], np.ndarray]] = {
    "01_fire_force_v2_inferno": track_01_fire_force_v2,
    "02_aura_charge_to_earth_shatter": track_02_aura_to_earth_shatter,
    "03_real_steel_anime_duel": track_03_real_steel_duel,
    "04_anime_melee_shock_punch": track_04_anime_shock_punch,
    "05_storm_suspense_reveal": track_05_storm_suspense_reveal,
    "06_deep_ocean_whale_v2": track_06_deep_ocean_whale_v2,
}


TARGET_LUFS = {
    "01_fire_force_v2_inferno": -14.2,
    "02_aura_charge_to_earth_shatter": -14.2,
    "03_real_steel_anime_duel": -14.2,
    "04_anime_melee_shock_punch": -15.0,
    "05_storm_suspense_reveal": -14.2,
    "06_deep_ocean_whale_v2": -16.0,
}


def main() -> None:
    assets_dir = ROOT / "assets" / "organic"
    out_dir = ROOT / "output" / "v2-showcase"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = []
    for name, fn in TRACKS.items():
        print(f"Generating {name}.wav ...", flush=True)
        audio = fn(assets_dir)
        wav_path = out_dir / f"{name}.wav"
        save_wav(wav_path, audio, sr=SR, ceiling_db=-1.0)
        pre = measure_wav(wav_path)
        target = TARGET_LUFS.get(name, -14.2)
        if pre["integrated_lufs"] is not None:
            delta_db = max(-9.0, min(6.0, target - pre["integrated_lufs"]))
            save_wav(wav_path, audio * db_to_lin(delta_db), sr=SR, ceiling_db=-1.0)
        stats = measure_wav(wav_path)
        report.append(stats)
        print(
            f"  -> {stats['duration_sec']}s | I={stats['integrated_lufs']} LUFS | "
            f"TP={stats['true_peak_dbtp']} dBTP | LRA={stats['lra_lu']} LU | "
            f"Crest={stats['crest_db']} dB | Silence={stats['silence_ratio_pct']}% | "
            f"Peak@{stats['peak_sec']}s",
            flush=True,
        )

    rep_path = save_report(report, out_dir / "report.json")
    print(f"\nSaved report: {rep_path}")


if __name__ == "__main__":
    main()
