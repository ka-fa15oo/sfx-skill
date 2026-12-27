#!/usr/bin/env python3
"""Direct any .mp4 with silence-budgeted, frame-locked hybrid SFX.

Usage:
  python3 scripts/direct_video.py input.mp4 --style anime-impact --out output.mp4 --before-after ba.mp4 --stems
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.analyze import analyze_video, probe_video
from engine.dsp import SR
from engine.mixer import render_cue_plan
from engine.spotter import STYLE_PROFILES, build_cue_plan

# Minimal 5x7 uppercase bitmap font (no libfreetype / drawtext dependency!)
_FONT_5X7: Dict[str, List[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
}


def _render_label_png(text: str, out_png: Path, scale: int = 4, pad_x: int = 18, pad_y: int = 12, accent=(255, 110, 60)) -> None:
    """Write a crisp RGBA PNG badge via ffmpeg rawvideo pipe (zero PIL/freetype dep)."""
    s = text.upper()
    glyph_w, glyph_h, gap = 5, 7, 1
    tw = (len(s) * (glyph_w + gap) - gap) * scale
    th = glyph_h * scale
    w = tw + pad_x * 2
    h = th + pad_y * 2
    # ffmpeg yuv/rgba dimensions even
    w = w + (w % 2)
    h = h + (h % 2)

    img = np.zeros((h, w, 4), dtype=np.uint8)
    # Dark translucent badge background
    img[:, :, 0] = 10
    img[:, :, 1] = 12
    img[:, :, 2] = 16
    img[:, :, 3] = 205
    # Left accent bar
    img[:, :6, 0] = accent[0]
    img[:, :6, 1] = accent[1]
    img[:, :6, 2] = accent[2]
    img[:, :6, 3] = 255

    cx = pad_x + 4
    cy = pad_y
    for ch in s:
        grid = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for ry, row in enumerate(grid):
            for rx, bit in enumerate(row):
                if bit == "1":
                    y0 = cy + ry * scale
                    x0 = cx + rx * scale
                    img[y0 : y0 + scale, x0 : x0 + scale, :3] = (245, 245, 248)
                    img[y0 : y0 + scale, x0 : x0 + scale, 3] = 255
        cx += (glyph_w + gap) * scale

    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{w}x{h}",
            "-i",
            "pipe:0",
            str(out_png),
        ],
        input=img.tobytes(),
        check=True,
    )


def build_before_after(silent_mp4: Path, sfx_mp4: Path, out_mp4: Path, style: str) -> None:
    """Create sequential SILENT -> 0.6s black gap -> SFX comparison MP4."""
    meta = probe_video(sfx_mp4)
    w, h, fps = meta["width"], meta["height"], meta["fps"]
    work = out_mp4.parent
    badge_silent = work / "_badge_silent.png"
    badge_sfx = work / "_badge_sfx.png"
    seg1 = work / "_ba_part1.mp4"
    seg_gap = work / "_ba_gap.mp4"
    seg2 = work / "_ba_part2.mp4"
    concat_txt = work / "_ba_concat.txt"

    _render_label_png("SILENT", badge_silent, scale=4, accent=(130, 140, 160))
    _render_label_png(f"SFX: {style.upper()}", badge_sfx, scale=4, accent=(255, 108, 52))

    # Part 1: original silent (padded with silent stereo track so concat matches)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(silent_mp4),
            "-i",
            str(badge_silent),
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=channel_layout=stereo:sample_rate={SR}",
            "-filter_complex",
            "[0:v][1:v]overlay=36:32[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            str(SR),
            str(seg1),
        ],
        check=True,
    )

    # 0.6s black silent divider
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={w}x{h}:r={fps:.4f}:d=0.6",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=channel_layout=stereo:sample_rate={SR}:d=0.6",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            str(SR),
            str(seg_gap),
        ],
        check=True,
    )

    # Part 2: SFX version
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(sfx_mp4),
            "-i",
            str(badge_sfx),
            "-filter_complex",
            "[0:v][1:v]overlay=36:32[v]",
            "-map",
            "[v]",
            "-map",
            "0:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            str(SR),
            str(seg2),
        ],
        check=True,
    )

    concat_txt.write_text(f"file '{seg1.name}'\nfile '{seg_gap.name}'\nfile '{seg2.name}'\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            str(out_mp4),
        ],
        check=True,
    )

    for tmp in (badge_silent, badge_sfx, seg1, seg_gap, seg2, concat_txt):
        try:
            tmp.unlink()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an MP4, build a silence-budgeted SFX plan, mix, and mux.")
    parser.add_argument("input", help="Input .mp4 video path")
    parser.add_argument("--style", default="anime-impact", choices=list(STYLE_PROFILES), help="Director style profile")
    parser.add_argument("--out", default=None, help="Output .mp4 path (default: <input_stem>_sfx.mp4 next to input)")
    parser.add_argument("--cues", default=None, help="Optional custom cues.json to render instead of auto-spotting")
    parser.add_argument("--stems", action="store_true", help="Export separate ambience/movement/impact/tail WAV stems")
    parser.add_argument("--analyze-only", action="store_true", help="Only write analysis.json and cues.json")
    parser.add_argument("--before-after", default=None, help="Optional sequential SILENT -> SFX comparison .mp4")
    args = parser.parse_args()

    video_in = Path(args.input).resolve()
    out_mp4 = Path(args.out).resolve() if args.out else video_in.with_name(f"{video_in.stem}_sfx.mp4")
    out_dir = out_mp4.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = ROOT / "assets" / "organic"

    print(f"[1/4] Analyzing {video_in.name} ...", flush=True)
    analysis = analyze_video(video_in, out_json=out_dir / "analysis.json")
    ev = analysis["events"]
    print(
        f"      {analysis['video']['duration_sec']}s @ {analysis['video']['fps']} fps | "
        f"flashes={len(ev['impact_flashes'])} | cuts={len(ev['scene_cuts'])} | "
        f"motion_bursts={len(ev['motion_bursts'])} | segments={len(analysis['segments'])}",
        flush=True,
    )
    for seg in analysis["segments"]:
        print(f"      seg {seg['index']}: {seg['t_start']:.2f}-{seg['t_end']:.2f}s mood={seg['mood']} blue={seg['blue_dominance']:.3f}", flush=True)

    if args.cues:
        print(f"[2/4] Loading custom cues from {args.cues} ...", flush=True)
        plan = json.loads(Path(args.cues).read_text(encoding="utf-8"))
    else:
        print(f"[2/4] Spotting cues (style={args.style}) ...", flush=True)
        plan = build_cue_plan(analysis, style=args.style, out_json=out_dir / "cues.json")
    print(f"      {len(plan['cues'])} cues written to {out_dir / 'cues.json'}", flush=True)

    if args.analyze_only:
        return

    print("[3/4] Mixing 4 buses, hit-stops, ducking, mastering & muxing ...", flush=True)
    qc = render_cue_plan(
        plan,
        video_in=video_in,
        assets_dir=assets_dir,
        video_out=out_mp4,
        analysis=analysis,
        export_stems=args.stems,
    )
    m = qc["metrics"]
    print(
        f"      -> {out_mp4.name} | I={m['integrated_lufs']} LUFS | TP={m['true_peak_dbtp']} dBTP | "
        f"LRA={m['lra_lu']} LU | Crest={m['crest_db']} dB | Silence={m['silence_ratio_pct']}% | Peak@{m['peak_sec']}s",
        flush=True,
    )
    if qc["hit_stop_gaps"]:
        gaps = ", ".join(f"{g['t_start']:.2f}-{g['t_end']:.2f}s ({g['ms']:.0f}ms)" for g in qc["hit_stop_gaps"])
        print(f"      hit-stop gaps: {gaps}", flush=True)

    if args.before_after:
        ba_path = Path(args.before_after).resolve()
        print(f"[4/4] Building before/after comparison -> {ba_path.name} ...", flush=True)
        build_before_after(video_in, out_mp4, ba_path, style=plan.get("style", args.style))
        print(f"      -> {ba_path}", flush=True)
    else:
        print("[4/4] Done.", flush=True)


if __name__ == "__main__":
    main()
