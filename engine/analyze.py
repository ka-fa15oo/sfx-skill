"""Zero-dependency .mp4 visual & audio analyzer (ffprobe + ffmpeg + NumPy).

Extracts frame-accurate impact flashes, hard scene cuts, motion bursts, sudden stops,
color-mood segments (e.g. deep-blue underwater vs warm/dark action), and optional
speech-activity map when the source video already has an audio track.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from engine.dsp import SR, fft_filter, load_audio_ffmpeg


def probe_video(video_path: Path | str) -> Dict[str, Any]:
    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"Video not found: {p}")

    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            str(p),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {p}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    rate_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
    num, den = rate_str.split("/") if "/" in rate_str else (rate_str, "1")
    fps = float(num) / max(float(den), 1e-6)
    duration = float(info.get("format", {}).get("duration", 0.0))

    return {
        "path": str(p.resolve()),
        "duration_sec": round(duration, 4),
        "fps": round(fps, 4),
        "width": int(v_stream.get("width", 0)),
        "height": int(v_stream.get("height", 0)),
        "has_audio": has_audio,
    }


def _extract_rgb_frames(video_path: Path, w: int = 160, h: int = 90) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"scale={w}:{h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True)
    raw = np.frombuffer(res.stdout, dtype=np.uint8)
    frame_size = w * h * 3
    n_frames = raw.size // frame_size
    if n_frames == 0:
        raise RuntimeError(f"Could not decode frames from {video_path}")
    return raw[: n_frames * frame_size].reshape(n_frames, h, w, 3).astype(np.float32) / 255.0


def _rgb_hist16(frame: np.ndarray) -> np.ndarray:
    bins = []
    for c in range(3):
        h, _ = np.histogram(frame[:, :, c], bins=16, range=(0.0, 1.0))
        bins.append(h.astype(np.float32))
    vec = np.concatenate(bins)
    s = float(np.sum(vec))
    return vec / s if s > 0 else vec


def _nms_peaks(values: np.ndarray, times: np.ndarray, threshold: float, min_gap_sec: float) -> List[Dict[str, float]]:
    """Non-maximum suppression returning strongest non-overlapping events."""
    candidates = np.flatnonzero(values >= threshold)
    if candidates.size == 0:
        return []
    # Sort descending by strength
    order = candidates[np.argsort(values[candidates])[::-1]]
    picked: List[int] = []
    for idx in order:
        t = float(times[idx])
        if all(abs(t - float(times[p])) >= min_gap_sec for p in picked):
            picked.append(int(idx))
    picked.sort()
    return [{"frame": i, "t": round(float(times[i]), 3), "score": round(float(values[i]), 4)} for i in picked]


def _analyze_orig_audio(video_path: Path, duration_sec: float, step_sec: float = 0.05) -> Dict[str, Any]:
    audio = load_audio_ffmpeg(video_path, sr=SR)
    mono = np.mean(audio, axis=1)
    # Speech band (300 - 3400 Hz)
    speech_band = fft_filter(mono, sr=SR, hp_hz=300.0, lp_hz=3400.0, slope_oct=0.35)[:, 0]

    win = int(round(step_sec * SR))
    n_win = max(1, mono.shape[0] // win)
    rms_db = []
    speech_active = []
    times = []
    for i in range(n_win):
        seg = mono[i * win : (i + 1) * win]
        sp = speech_band[i * win : (i + 1) * win]
        r_all = float(np.sqrt(np.mean(seg ** 2)))
        r_sp = float(np.sqrt(np.mean(sp ** 2)))
        db = float(20.0 * np.log10(max(r_all, 1e-9)))
        ratio = r_sp / max(r_all, 1e-9)
        rms_db.append(round(db, 2))
        speech_active.append(bool(db > -34.0 and ratio > 0.42))
        times.append(round(min(duration_sec, (i + 0.5) * step_sec), 3))

    return {
        "step_sec": step_sec,
        "times": times,
        "rms_db": rms_db,
        "speech_active": speech_active,
        "speech_ratio_pct": round(float(np.mean(speech_active)) * 100.0, 1) if speech_active else 0.0,
    }


def analyze_video(video_path: Path | str, out_json: Path | str | None = None) -> Dict[str, Any]:
    meta = probe_video(video_path)
    p = Path(meta["path"])
    frames = _extract_rgb_frames(p, w=160, h=90)
    n_frames = frames.shape[0]
    fps = meta["fps"] if meta["fps"] > 0 else n_frames / max(meta["duration_sec"], 1e-3)
    times = np.arange(n_frames, dtype=np.float64) / fps

    # Per-frame luma & color-mood statistics
    luma_img = 0.2126 * frames[:, :, :, 0] + 0.7152 * frames[:, :, :, 1] + 0.0722 * frames[:, :, :, 2]
    luma = np.mean(luma_img, axis=(1, 2))
    darkness = np.mean(luma_img < 0.20, axis=(1, 2))
    r_mean = np.mean(frames[:, :, :, 0], axis=(1, 2))
    g_mean = np.mean(frames[:, :, :, 1], axis=(1, 2))
    b_mean = np.mean(frames[:, :, :, 2], axis=(1, 2))
    blue_dom = b_mean - np.maximum(r_mean, g_mean * 0.85)
    warm_dom = r_mean - b_mean

    luma_jump = np.zeros(n_frames, dtype=np.float64)
    luma_jump[1:] = np.maximum(0.0, luma[1:] - luma[:-1])

    motion = np.zeros(n_frames, dtype=np.float64)
    motion[1:] = np.mean(np.abs(luma_img[1:] - luma_img[:-1]), axis=(1, 2))
    # Smooth motion slightly to find acceleration / sudden stops
    k = np.ones(3, dtype=np.float64) / 3.0
    motion_sm = np.convolve(motion, k, mode="same")
    motion_drop = np.zeros(n_frames, dtype=np.float64)
    motion_drop[2:] = np.maximum(0.0, motion_sm[:-2] - motion_sm[2:])

    # 16-bin RGB histogram distance + brightness-invariant chroma direction shift
    hists = np.stack([_rgb_hist16(frames[i]) for i in range(n_frames)], axis=0)
    scene_diff = np.zeros(n_frames, dtype=np.float64)
    scene_diff[1:] = 0.5 * np.sum(np.abs(hists[1:] - hists[:-1]), axis=1)

    px_diff = np.zeros(n_frames, dtype=np.float64)
    px_diff[1:] = np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1, 2, 3))

    mean_rgb = np.stack((r_mean, g_mean, b_mean), axis=1)
    norms = np.maximum(np.linalg.norm(mean_rgb, axis=1, keepdims=True), 1e-4)
    chroma_vec = mean_rgb / norms
    chroma_shift = np.zeros(n_frames, dtype=np.float64)
    chroma_shift[1:] = np.maximum(0.0, 1.0 - np.sum(chroma_vec[1:] * chroma_vec[:-1], axis=1))
    # Only count chroma shifts when actual pixel change is meaningful (ignores dark compression flicker)
    cut_score = scene_diff + np.where(px_diff >= 0.020, chroma_shift * 2.2, 0.0)

    # 1) Impact flashes: sharp positive luma jump (e.g. white anime impact frames)
    flashes = _nms_peaks(luma_jump, times, threshold=0.22, min_gap_sec=0.6)
    # Also catch very brief localized bright diagonal slash spikes via 99th pct jump
    hi_pct = np.percentile(luma_img, 99.0, axis=(1, 2))
    hi_jump = np.zeros(n_frames, dtype=np.float64)
    hi_jump[1:] = np.maximum(0.0, hi_pct[1:] - hi_pct[:-1])
    slash_flashes = _nms_peaks(hi_jump, times, threshold=0.38, min_gap_sec=0.6)

    # Merge flashes (keep stronger if within 0.35s)
    all_flashes = sorted(
        [{"type": "impact_flash", **f, "kind": "global"} for f in flashes]
        + [
            {"type": "impact_flash", **s, "kind": "local_spike"}
            for s in slash_flashes
            if all(abs(s["t"] - f["t"]) > 0.35 for f in flashes)
        ],
        key=lambda x: x["t"],
    )

    # 2) Hard scene cuts (exclude frames directly caused by ANY impact flash)
    raw_cuts = _nms_peaks(cut_score, times, threshold=0.26, min_gap_sec=1.0)
    scene_cuts = [
        c
        for c in raw_cuts
        if c["t"] > 0.4
        and c["t"] < meta["duration_sec"] - 0.4
        and px_diff[c["frame"]] >= 0.020
        and all(abs(c["t"] - f["t"]) > 0.30 for f in all_flashes)
    ]

    # 3) Motion bursts & isolated pulse jumps (relative to local preceding stillness)
    prev_baseline = np.zeros(n_frames, dtype=np.float64)
    for i in range(1, n_frames):
        lo = max(0, i - 10)
        prev_baseline[i] = float(np.median(motion[lo:i])) if i > lo else 0.0
    burst_signal = np.where(
        (motion >= 0.024) & (motion >= np.maximum(prev_baseline * 4.5, 0.024)),
        motion,
        0.0,
    )
    motion_bursts = [
        b
        for b in _nms_peaks(burst_signal, times, threshold=0.024, min_gap_sec=0.7)
        if all(abs(b["t"] - f["t"]) > 0.30 for f in all_flashes)
        and all(abs(b["t"] - c["t"]) > 0.30 for c in scene_cuts)
    ]

    # 4) Sudden stops
    stop_thr = max(0.045, float(np.percentile(motion_drop, 95)))
    sudden_stops = [
        s
        for s in _nms_peaks(motion_drop, times, threshold=stop_thr, min_gap_sec=0.8)
        if all(abs(s["t"] - f["t"]) > 0.3 for f in all_flashes)
    ]

    # 5) Segment summary divided by scene cuts
    bounds = [0.0] + [c["t"] for c in scene_cuts] + [meta["duration_sec"]]
    segments: List[Dict[str, Any]] = []
    for idx in range(len(bounds) - 1):
        t0, t1 = float(bounds[idx]), float(bounds[idx + 1])
        mask = (times >= t0) & (times < t1)
        if not np.any(mask):
            continue
        seg_motion = float(np.mean(motion[mask]))
        seg_dark = float(np.mean(darkness[mask]))
        seg_blue = float(np.mean(blue_dom[mask]))
        seg_warm = float(np.mean(warm_dom[mask]))
        seg_luma = float(np.mean(luma[mask]))

        if seg_blue > 0.06 and seg_motion < 0.035:
            mood = "deep_blue_calm"
        elif seg_warm > 0.05:
            mood = "warm_energy"
        elif seg_dark > 0.65 and seg_motion >= 0.015:
            mood = "dark_action"
        elif seg_motion < 0.018:
            mood = "calm_minimal"
        else:
            mood = "neutral_motion"

        segments.append(
            {
                "index": idx,
                "t_start": round(t0, 3),
                "t_end": round(t1, 3),
                "duration_sec": round(t1 - t0, 3),
                "mood": mood,
                "avg_luma": round(seg_luma, 4),
                "avg_darkness": round(seg_dark, 4),
                "avg_motion": round(seg_motion, 4),
                "blue_dominance": round(seg_blue, 4),
                "warm_dominance": round(seg_warm, 4),
            }
        )

    # 6) Quiet visual stretches (> 1.5s of low motion)
    quiet_stretches: List[Dict[str, Any]] = []
    low = motion < 0.020
    run_start = None
    for i, flag in enumerate(low):
        if flag and run_start is None:
            run_start = i
        elif (not flag) and run_start is not None:
            dur = float(times[i] - times[run_start])
            if dur >= 1.5:
                quiet_stretches.append(
                    {"t_start": round(float(times[run_start]), 3), "t_end": round(float(times[i]), 3), "duration_sec": round(dur, 3)}
                )
            run_start = None
    if run_start is not None:
        dur = float(times[-1] - times[run_start])
        if dur >= 1.5:
            quiet_stretches.append(
                {"t_start": round(float(times[run_start]), 3), "t_end": round(float(meta["duration_sec"]), 3), "duration_sec": round(dur, 3)}
            )

    audio_info = _analyze_orig_audio(p, meta["duration_sec"]) if meta["has_audio"] else None

    result: Dict[str, Any] = {
        "video": meta,
        "frames_analyzed": n_frames,
        "events": {
            "impact_flashes": all_flashes,
            "scene_cuts": scene_cuts,
            "motion_bursts": motion_bursts,
            "sudden_stops": sudden_stops,
        },
        "segments": segments,
        "quiet_stretches": quiet_stretches,
        "audio": audio_info,
    }

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return result
