"""4-bus studio mixer, frame-accurate alignment, ducking, mastering & MP4 muxer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from engine.dsp import (
    SR,
    apply_fade,
    cut_with_microfade,
    db_to_lin,
    fft_filter,
    load_audio_ffmpeg,
    place,
    save_wav,
    soft_limit,
    sweep_filter,
)
from engine.library import GENERATORS
from engine.measure import measure_wav

BUS_NAMES = ("ambience", "movement", "impact", "tail")


def _apply_duck_envelope(
    audio: np.ndarray,
    windows: List[Tuple[float, float, float, float, float]],
    sr: int = SR,
) -> np.ndarray:
    """Apply smooth gain ducking windows: (t_duck_start, t_hold_end, duck_db, atk_ms, rel_ms)."""
    if not windows:
        return audio
    n = audio.shape[0]
    env_db = np.zeros(n, dtype=np.float64)
    for t0, t1, duck_db, atk_ms, rel_ms in windows:
        i0 = max(0, min(n, int(round(t0 * sr))))
        i1 = max(i0, min(n, int(round(t1 * sr))))
        atk = max(1, int(round(atk_ms * 1e-3 * sr)))
        rel = max(1, int(round(rel_ms * 1e-3 * sr)))
        i_atk = max(0, i0 - atk)
        i_rel = min(n, i1 + rel)

        w_db = np.zeros(n, dtype=np.float64)
        if i0 > i_atk:
            w_db[i_atk:i0] = np.linspace(0.0, duck_db, i0 - i_atk)
        w_db[i0:i1] = duck_db
        if i_rel > i1:
            w_db[i1:i_rel] = np.linspace(duck_db, 0.0, i_rel - i1)
        # Take strongest attenuation where windows overlap
        env_db = np.minimum(env_db, w_db)
    return audio * (10.0 ** (env_db / 20.0))[:, None]


def _apply_speech_protection(
    ambience: np.ndarray,
    movement: np.ndarray,
    audio_analysis: Dict[str, Any],
    sr: int = SR,
) -> Tuple[np.ndarray, np.ndarray]:
    """Carve space for speech: smooth -6 dB duck + gentle mid-band dip on ambience."""
    active = audio_analysis.get("speech_active", [])
    step = float(audio_analysis.get("step_sec", 0.05))
    if not active or not any(active):
        return ambience, movement

    windows: List[Tuple[float, float, float, float, float]] = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif (not flag) and start is not None:
            windows.append((start * step, i * step, -6.0, 90.0, 260.0))
            start = None
    if start is not None:
        windows.append((start * step, len(active) * step, -6.0, 90.0, 260.0))

    amb = _apply_duck_envelope(ambience, windows, sr=sr)
    # Gentle notch feel in 1-3.5 kHz presence band
    mid = fft_filter(amb, sr=sr, hp_hz=1000.0, lp_hz=3500.0, slope_oct=0.45)
    amb = amb - mid * 0.25
    mov = _apply_duck_envelope(movement, windows, sr=sr)
    return amb, mov


def _mux_video_audio(video_in: Path, wav_in: Path, video_out: Path) -> None:
    video_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_in),
        "-i",
        str(wav_in),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ar",
        str(SR),
        "-shortest",
        str(video_out),
    ]
    subprocess.run(cmd, check=True)


def render_cue_plan(
    plan: Dict[str, Any],
    video_in: Path | str,
    assets_dir: Path | str,
    video_out: Path | str,
    analysis: Dict[str, Any] | None = None,
    export_stems: bool = False,
) -> Dict[str, Any]:
    v_in = Path(video_in)
    v_out = Path(video_out)
    a_dir = Path(assets_dir)
    out_dir = v_out.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    dur = float(plan["duration_sec"])
    n_total = int(round(dur * SR))
    buses: Dict[str, np.ndarray] = {b: np.zeros((n_total, 2), dtype=np.float64) for b in BUS_NAMES}

    has_orig_audio = bool(analysis and analysis.get("video", {}).get("has_audio"))
    orig = np.zeros((n_total, 2), dtype=np.float64)
    if has_orig_audio:
        raw_orig = load_audio_ffmpeg(v_in, sr=SR)
        take = min(n_total, raw_orig.shape[0])
        orig[:take] = raw_orig[:take]

    pre_silences: List[Tuple[float, float]] = []
    duck_windows: List[Tuple[float, float, float, float, float]] = []
    muffle_events: List[Tuple[float, float]] = []
    lineage: List[Dict[str, Any]] = []

    for cue in plan.get("cues", []):
        kind = cue["kind"]
        bus = cue["bus"]
        if kind not in GENERATORS:
            raise KeyError(f"Unknown SFX generator: {kind}")
        if bus not in buses:
            raise KeyError(f"Unknown bus: {bus}")

        fn = GENERATORS[kind]
        params = dict(cue.get("params", {}))
        clip, peak_offset_sec, meta = fn(
            a_dir,
            duration=float(cue.get("duration", 1.0)),
            intensity=float(cue.get("intensity", 0.8)),
            **params,
        )

        # Frame-accurate anchor alignment!
        if "t_hit" in cue:
            start_sec = float(cue["t_hit"]) - peak_offset_sec
            anchor_sec = float(cue["t_hit"])
        else:
            start_sec = float(cue.get("t_start", 0.0))
            anchor_sec = start_sec

        gain_db = float(cue.get("gain_db", 0.0))
        place(buses[bus], clip, start_sec, gain_db=gain_db, sr=SR)

        pre_ms = float(cue.get("pre_silence_ms", 0.0))
        if pre_ms > 0:
            pre_silences.append((max(0.0, anchor_sec - pre_ms / 1000.0), anchor_sec))

        duck_db = float(cue.get("pre_lap_duck_db", 0.0))
        if duck_db < -0.1:
            duck_windows.append((max(0.0, anchor_sec - 0.08), anchor_sec + 0.35, duck_db, 70.0, 480.0))

        muf_sec = float(cue.get("shock_muffle_sec", 0.0))
        if muf_sec > 0.2:
            muffle_events.append((anchor_sec + 0.42, anchor_sec + 0.42 + muf_sec))

        lineage.append(
            {
                "id": cue["id"],
                "bus": bus,
                "kind": kind,
                "anchor_sec": round(anchor_sec, 3),
                "start_sec": round(start_sec, 3),
                "peak_offset_sec": round(peak_offset_sec, 3),
                **meta,
            }
        )

    # Apply pre-lap ducking to ambience & orig
    buses["ambience"] = _apply_duck_envelope(buses["ambience"], duck_windows, sr=SR)
    if has_orig_audio:
        orig = _apply_duck_envelope(orig, duck_windows, sr=SR)

    # Apply speech protection if original audio contains speech
    if has_orig_audio and analysis and analysis.get("audio"):
        buses["ambience"], buses["movement"] = _apply_speech_protection(
            buses["ambience"], buses["movement"], analysis["audio"], sr=SR
        )

    # Apply post-impact ear-muffling shock on ambience & tail
    for t0, t1 in muffle_events:
        s0 = max(0, min(n_total, int(round(t0 * SR))))
        s1 = max(s0, min(n_total, int(round(t1 * SR))))
        if s1 - s0 > 2048:
            for bname in ("ambience", "tail"):
                seg = buses[bname][s0:s1]
                muf = sweep_filter(
                    seg,
                    lp_curve=lambda u: 440.0 + 9600.0 * (np.clip((u - 0.14) / 0.86, 0.0, 1.0) ** 2.0),
                )
                fade = min(seg.shape[0] // 4, int(0.18 * SR))
                env = np.ones(seg.shape[0])
                if fade > 1:
                    env[:fade] = np.linspace(0.0, 1.0, fade)
                    env[-fade:] = np.linspace(1.0, 0.0, fade)
                buses[bname][s0:s1] = seg * (1.0 - env[:, None]) + muf * env[:, None]

    # Carve razor-sharp absolute silence gaps (audio hit-stops!)
    for s_start, s_end in pre_silences:
        for bname in ("ambience", "movement", "tail"):
            buses[bname] = cut_with_microfade(buses[bname], s_start, s_end, fade_ms=2.0, sr=SR)
        if has_orig_audio:
            orig = cut_with_microfade(orig, s_start, s_end, fade_ms=2.0, sr=SR)
        # Ensure impact doesn't leak pre-peak artifacts inside the silence window
        buses["impact"] = cut_with_microfade(buses["impact"], s_start, max(s_start, s_end - 0.002), fade_ms=1.5, sr=SR)

    # Sum 4 buses (+ original audio if present)
    mix = buses["ambience"] + buses["movement"] + buses["impact"] + buses["tail"]
    if has_orig_audio:
        mix += orig
    mix = apply_fade(mix, fade_in_ms=20.0, fade_out_ms=250.0)

    # Two-pass loudness normalization toward style target LUFS while protecting transients
    target_lufs = float(plan.get("target_lufs", -14.5))
    tmp_wav = out_dir / "_tmp_premaster.wav"
    save_wav(tmp_wav, mix, sr=SR, ceiling_db=-0.5)
    pre_stats = measure_wav(tmp_wav)
    try:
        tmp_wav.unlink()
    except OSError:
        pass

    if pre_stats["integrated_lufs"] is not None:
        delta_db = max(-10.0, min(8.0, target_lufs - pre_stats["integrated_lufs"]))
        mix = mix * db_to_lin(delta_db)

    master = soft_limit(mix, ceiling_db=-1.0, drive=1.0)
    master_wav = out_dir / "sfx_master.wav"
    save_wav(master_wav, master, sr=SR, ceiling_db=-1.0)

    stem_paths: Dict[str, str] = {}
    if export_stems:
        stem_dir = out_dir / "stems"
        stem_dir.mkdir(parents=True, exist_ok=True)
        for bname, buf in buses.items():
            sp = stem_dir / f"{bname}.wav"
            save_wav(sp, buf, sr=SR, ceiling_db=-1.0)
            stem_paths[bname] = str(sp)

    # Mux master WAV into final MP4 (-c:v copy, untouched visual quality!)
    _mux_video_audio(v_in, master_wav, v_out)

    qc = {
        "style": plan.get("style"),
        "video_in": str(v_in),
        "video_out": str(v_out),
        "master_wav": str(master_wav),
        "target_lufs": target_lufs,
        "metrics": measure_wav(master_wav),
        "stems": stem_paths,
        "hit_stop_gaps": [{"t_start": round(a, 3), "t_end": round(b, 3), "ms": round((b - a) * 1000.0, 1)} for a, b in pre_silences],
        "cue_count": len(lineage),
        "sources": lineage,
    }
    qc_path = out_dir / "qc_report.json"
    qc_path.write_text(json.dumps(qc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return qc
