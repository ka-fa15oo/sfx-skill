#!/usr/bin/env python3
"""Generate all 8 ear-test WAVs and write objective LUFS / peak measurements."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.dsp import SR, save_wav
from engine.measure import measure_wav, save_report
from engine.recipes import RECIPES


def main() -> None:
    assets_dir = ROOT / "assets" / "organic"
    out_dir = ROOT / "output" / "ear-tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = []
    for name, fn in RECIPES.items():
        print(f"Generating {name}.wav ...", flush=True)
        audio = fn(assets_dir)
        wav_path = out_dir / f"{name}.wav"
        save_wav(wav_path, audio, sr=SR, ceiling_db=-1.0)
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
