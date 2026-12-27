"""Objective audio measurement via FFmpeg ebur128 + NumPy."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np

from engine.dsp import SR, db_to_lin, load_audio_ffmpeg


def _parse_ebur128(stderr: str) -> Dict[str, float | None]:
    result: Dict[str, float | None] = {
        "integrated_lufs": None,
        "lra_lu": None,
        "true_peak_dbtp": None,
    }
    m_i = re.search(r"Integrated loudness:\s*I:\s*([-\d.]+)\s*LUFS", stderr, re.S)
    if m_i:
        result["integrated_lufs"] = float(m_i.group(1))
    m_lra = re.search(r"Loudness range:\s*LRA:\s*([-\d.]+)\s*LU", stderr, re.S)
    if m_lra:
        result["lra_lu"] = float(m_lra.group(1))
    m_tp = re.search(r"True peak:\s*Peak:\s*([-\d.]+)\s*dBFS", stderr, re.S)
    if m_tp:
        result["true_peak_dbtp"] = float(m_tp.group(1))
    return result


def measure_wav(path: Path | str, silence_db: float = -45.0) -> Dict[str, Any]:
    p = Path(path)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(p),
            "-filter_complex",
            "ebur128=peak=true:framelog=quiet",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    ebu = _parse_ebur128(proc.stderr)

    audio = load_audio_ffmpeg(p, sr=SR)
    dur = audio.shape[0] / SR
    mono = np.max(np.abs(audio), axis=1)
    peak_idx = int(np.argmax(mono))
    peak_sec = peak_idx / SR
    sample_peak_db = float(20.0 * np.log10(max(float(mono[peak_idx]), 1e-9)))

    # 20 ms window RMS for silence ratio
    win = int(0.02 * SR)
    n_win = audio.shape[0] // win
    if n_win > 0:
        frames = audio[: n_win * win].reshape(n_win, win, 2)
        rms = np.sqrt(np.mean(frames ** 2, axis=(1, 2)))
        silent = np.mean(rms < db_to_lin(silence_db)) * 100.0
    else:
        silent = 0.0

    # Crest factor (dynamic punch measure)
    rms_all = float(np.sqrt(np.mean(audio ** 2)))
    rms_all_db = float(20.0 * np.log10(max(rms_all, 1e-9)))
    crest_db = sample_peak_db - rms_all_db

    return {
        "file": p.name,
        "path": str(p),
        "duration_sec": round(dur, 3),
        "integrated_lufs": round(ebu["integrated_lufs"], 2) if ebu["integrated_lufs"] is not None else None,
        "lra_lu": round(ebu["lra_lu"], 2) if ebu["lra_lu"] is not None else None,
        "true_peak_dbtp": round(ebu["true_peak_dbtp"], 2) if ebu["true_peak_dbtp"] is not None else None,
        "sample_peak_dbfs": round(sample_peak_db, 2),
        "rms_dbfs": round(rms_all_db, 2),
        "crest_db": round(crest_db, 2),
        "silence_ratio_pct": round(float(silent), 1),
        "peak_sec": round(peak_sec, 3),
    }


def save_report(entries: list[Dict[str, Any]], out_path: Path | str) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p
