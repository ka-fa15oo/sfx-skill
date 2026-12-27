"""Core 48 kHz stereo float64 DSP helpers (NumPy + FFmpeg + SoX, zero pip extras)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Callable, Tuple

import numpy as np

SR = 48000


def ensure_stereo(x: np.ndarray) -> np.ndarray:
    """Ensure shape is (N, 2) float64."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return np.column_stack((arr, arr))
    if arr.ndim == 2 and arr.shape[1] == 1:
        return np.column_stack((arr[:, 0], arr[:, 0]))
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, :2].copy()
    raise ValueError(f"Unsupported audio shape: {arr.shape}")


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(lin: float, floor: float = 1e-9) -> float:
    return float(20.0 * np.log10(max(abs(lin), floor)))


def load_audio_ffmpeg(path: Path | str, sr: int = SR, pitch_semitones: float = 0.0) -> np.ndarray:
    """Decode any audio file via ffmpeg into (N, 2) float64 at target sample rate."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio asset not found: {p}")

    # Optional natural pitch/speed shift (lower = heavier/larger physical scale)
    rate_factor = 2.0 ** (pitch_semitones / 12.0)
    filters = []
    if abs(pitch_semitones) > 1e-4:
        # Probe source sample rate so asetrate shifts accurately
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(p),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        src_sr = float(probe.stdout.strip() or sr)
        filters.append(f"asetrate={src_sr * rate_factor:.2f}")
        filters.append(f"aresample={sr}")

    cmd = ["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a:0", "-vn"]
    if filters:
        cmd += ["-af", ",".join(filters)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "pipe:1"]

    res = subprocess.run(cmd, check=True, capture_output=True)
    data = np.frombuffer(res.stdout, dtype=np.float32)
    if data.size == 0:
        raise RuntimeError(f"Decoded empty audio from {p}")
    return data.reshape(-1, 2).astype(np.float64)


def _true_peak_estimate(audio: np.ndarray, oversample: int = 4) -> float:
    """Fast 4x FFT oversampled true-peak estimate."""
    n = audio.shape[0]
    if n == 0:
        return 0.0
    # Compute in chunks to keep memory modest for long clips
    chunk = 65536
    max_pk = 0.0
    for start in range(0, n, chunk):
        seg = audio[start : start + chunk]
        m = seg.shape[0]
        if m < 16:
            max_pk = max(max_pk, float(np.max(np.abs(seg))))
            continue
        spec = np.fft.rfft(seg, axis=0)
        pad_len = m * oversample
        pad_spec = np.zeros((pad_len // 2 + 1, seg.shape[1]), dtype=spec.dtype)
        pad_spec[: spec.shape[0]] = spec
        up = np.fft.irfft(pad_spec, n=pad_len, axis=0) * oversample
        max_pk = max(max_pk, float(np.max(np.abs(up))))
    return max_pk


def soft_limit(audio: np.ndarray, ceiling_db: float = -1.0, drive: float = 1.0) -> np.ndarray:
    """Gentle transparent soft-limiter followed by oversampled true-peak ceiling."""
    x = ensure_stereo(audio) * drive
    ceiling = db_to_lin(ceiling_db)
    # Soft knee above 0.72 * ceiling using smooth tanh saturation
    knee = 0.72 * ceiling
    mag = np.abs(x)
    over = mag > knee
    if np.any(over):
        span = ceiling - knee
        y_over = knee + span * np.tanh((mag[over] - knee) / max(span, 1e-6))
        x = x.copy()
        x[over] = np.sign(x[over]) * y_over

    tp = _true_peak_estimate(x)
    if tp > ceiling:
        x = x * (ceiling / tp)
    return x


def save_wav(path: Path | str, audio: np.ndarray, sr: int = SR, ceiling_db: float = -1.0) -> Path:
    """Write safe 16-bit stereo PCM WAV with true-peak limiting."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    y = soft_limit(audio, ceiling_db=ceiling_db, drive=1.0)
    pcm = np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return p


def _write_temp_wav(audio: np.ndarray, sr: int = SR) -> str:
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    y = ensure_stereo(audio)
    # Write 32-bit float WAV via ffmpeg or normalized 24-bit? Use sox/ffmpeg friendly 16-bit after headroom scaling
    peak = max(float(np.max(np.abs(y))), 1e-9)
    scale = min(1.0, 0.9 / peak)
    pcm = np.clip(np.round(y * scale * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(tmp, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return tmp, scale


def apply_sox_reverb(
    audio: np.ndarray,
    sr: int = SR,
    reverberance: float = 70.0,
    hf_damping: float = 60.0,
    room_scale: float = 85.0,
    stereo_depth: float = 100.0,
    pre_delay_ms: float = 20.0,
    wet_only: bool = True,
    tail_sec: float = 2.0,
) -> np.ndarray:
    """High-quality stereo algorithmic reverb via SoX."""
    y = ensure_stereo(audio)
    if tail_sec > 0:
        pad = np.zeros((int(round(tail_sec * sr)), 2), dtype=np.float64)
        y = np.vstack((y, pad))

    in_path, scale = _write_temp_wav(y, sr=sr)
    fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = ["sox", in_path, out_path, "reverb"]
        if wet_only:
            cmd.append("-w")
        cmd += [
            f"{reverberance:.1f}",
            f"{hf_damping:.1f}",
            f"{room_scale:.1f}",
            f"{stereo_depth:.1f}",
            f"{pre_delay_ms:.1f}",
            "0",
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        wet = load_audio_ffmpeg(out_path, sr=sr)
        return wet / max(scale, 1e-6)
    finally:
        for fp in (in_path, out_path):
            try:
                os.remove(fp)
            except OSError:
                pass


def trim_leading_silence(audio: np.ndarray, threshold_db: float = -45.0, sr: int = SR, pad_ms: float = 2.0) -> np.ndarray:
    """Strip leading dead air so cues align tightly to visual frames."""
    y = ensure_stereo(audio)
    mono = np.max(np.abs(y), axis=1)
    thresh = db_to_lin(threshold_db)
    idx = np.flatnonzero(mono >= thresh)
    if idx.size == 0:
        return y
    pad = int(round(pad_ms * 1e-3 * sr))
    start = max(0, int(idx[0]) - pad)
    return y[start:]


def find_peak_index(audio: np.ndarray, smooth_ms: float = 2.0, sr: int = SR) -> int:
    """Find the index of the sharpest primary transient/energy peak."""
    y = ensure_stereo(audio)
    env = np.max(np.abs(y), axis=1)
    win = max(1, int(round(smooth_ms * 1e-3 * sr)))
    if win > 1 and env.size > win:
        kernel = np.ones(win, dtype=np.float64) / win
        env = np.convolve(env, kernel, mode="same")
    return int(np.argmax(env))


def find_loudest_window(audio: np.ndarray, window_sec: float, sr: int = SR, hop_sec: float = 0.25) -> Tuple[int, int]:
    """Select the highest-RMS coherent window from a long organic recording."""
    y = ensure_stereo(audio)
    win = int(round(window_sec * sr))
    if y.shape[0] <= win:
        return 0, y.shape[0]
    hop = max(1, int(round(hop_sec * sr)))
    mono_sq = np.mean(y ** 2, axis=1)
    best_score = -1.0
    best_start = 0
    for start in range(0, y.shape[0] - win + 1, hop):
        seg = mono_sq[start : start + win]
        rms = float(np.sqrt(np.mean(seg)))
        # Favor sustained richness over single brief spikes
        q25 = float(np.percentile(seg, 25)) ** 0.5
        score = rms * 0.65 + q25 * 0.35
        if score > best_score:
            best_score = score
            best_start = start
    return best_start, best_start + win


def apply_fade(audio: np.ndarray, fade_in_ms: float = 0.0, fade_out_ms: float = 0.0, sr: int = SR, curve: float = 1.0) -> np.ndarray:
    """Apply click-free fade-in / fade-out in milliseconds."""
    y = ensure_stereo(audio).copy()
    n = y.shape[0]
    if fade_in_ms > 0:
        fi = min(n, int(round(fade_in_ms * 1e-3 * sr)))
        if fi > 1:
            t = np.linspace(0.0, 1.0, fi) ** curve
            y[:fi] *= t[:, None]
    if fade_out_ms > 0:
        fo = min(n, int(round(fade_out_ms * 1e-3 * sr)))
        if fo > 1:
            t = np.linspace(1.0, 0.0, fo) ** curve
            y[n - fo :] *= t[:, None]
    return y


def fft_filter(
    audio: np.ndarray,
    sr: int = SR,
    hp_hz: float | None = None,
    lp_hz: float | None = None,
    slope_oct: float = 0.35,
) -> np.ndarray:
    """Linear-phase raised-cosine FFT highpass/lowpass/bandpass filter."""
    y = ensure_stereo(audio)
    n = y.shape[0]
    if n < 8:
        return y
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mask = np.ones_like(freqs, dtype=np.float64)

    if hp_hz is not None and hp_hz > 0:
        lo = max(1e-3, hp_hz * (2.0 ** (-slope_oct)))
        hi = hp_hz * (2.0 ** slope_oct)
        hp = np.ones_like(freqs)
        hp[freqs <= lo] = 0.0
        mid = (freqs > lo) & (freqs < hi)
        if np.any(mid):
            u = (np.log2(freqs[mid]) - np.log2(lo)) / max(np.log2(hi) - np.log2(lo), 1e-6)
            hp[mid] = 0.5 * (1.0 - np.cos(np.pi * u))
        mask *= hp

    if lp_hz is not None and lp_hz > 0:
        lo = max(1e-3, lp_hz * (2.0 ** (-slope_oct)))
        hi = lp_hz * (2.0 ** slope_oct)
        lp = np.ones_like(freqs)
        lp[freqs >= hi] = 0.0
        mid = (freqs > lo) & (freqs < hi)
        if np.any(mid):
            u = (np.log2(freqs[mid]) - np.log2(lo)) / max(np.log2(hi) - np.log2(lo), 1e-6)
            lp[mid] = 0.5 * (1.0 + np.cos(np.pi * u))
        mask *= lp

    spec = np.fft.rfft(y, axis=0)
    spec *= mask[:, None]
    return np.fft.irfft(spec, n=n, axis=0)


def sweep_filter(
    audio: np.ndarray,
    sr: int = SR,
    hp_curve: Callable[[np.ndarray], np.ndarray] | None = None,
    lp_curve: Callable[[np.ndarray], np.ndarray] | None = None,
    block_size: int = 1024,
    hop_size: int = 256,
) -> np.ndarray:
    """Smooth overlap-add time-varying FFT filter (never blows up, stereo-safe)."""
    y = ensure_stereo(audio)
    n = y.shape[0]
    if n < block_size:
        return y
    win = np.hanning(block_size)
    # Periodic-ish WOLA normalization buffer
    out = np.zeros_like(y)
    norm = np.zeros(n, dtype=np.float64)
    freqs = np.fft.rfftfreq(block_size, d=1.0 / sr)
    safe_freqs = np.maximum(freqs, 1.0)
    log_f = np.log2(safe_freqs)

    t_all = np.arange(0, n - block_size + 1, hop_size)
    if t_all.size == 0 or t_all[-1] != n - block_size:
        t_all = np.append(t_all, n - block_size)
    norm_t = (t_all + block_size * 0.5) / max(n, 1)

    hp_vals = hp_curve(norm_t) if hp_curve is not None else None
    lp_vals = lp_curve(norm_t) if lp_curve is not None else None

    for i, start in enumerate(t_all):
        seg = y[start : start + block_size] * win[:, None]
        spec = np.fft.rfft(seg, axis=0)
        mask = np.ones_like(freqs)
        if hp_vals is not None:
            fc = max(10.0, float(hp_vals[i]))
            lo = np.log2(fc) - 0.35
            hi = np.log2(fc) + 0.35
            u = np.clip((log_f - lo) / (hi - lo), 0.0, 1.0)
            mask *= 0.5 * (1.0 - np.cos(np.pi * u))
            mask[0] = 0.0
        if lp_vals is not None:
            fc = max(25.0, float(lp_vals[i]))
            lo = np.log2(fc) - 0.35
            hi = np.log2(fc) + 0.35
            u = np.clip((log_f - lo) / (hi - lo), 0.0, 1.0)
            mask *= 0.5 * (1.0 + np.cos(np.pi * u))
        filt = np.fft.irfft(spec * mask[:, None], n=block_size, axis=0)
        out[start : start + block_size] += filt * win[:, None]
        norm[start : start + block_size] += win ** 2

    nz = norm > 1e-6
    out[nz] /= norm[nz, None]
    return out


def koyama_overdrive(
    x: np.ndarray,
    sr: int = SR,
    drive: float = 6.5,
    asymmetry: float = 0.18,
    grit_mix: float = 0.20,
    sub_split_hz: float = 62.0,
    upper_lp_hz: float = 1100.0,
    crush_step: int = 3,
) -> np.ndarray:
    """Signature JoJo / Fire Force dirty bass processor.

    Keeps sub-bass (< 62 Hz) rock-solid mono and clean, while driving the harmonic
    upper layer with asymmetric tanh saturation + subtle sample-hold grit so the
    bass feels huge on headphones AND cuts violently through small phone speakers.
    """
    sig = ensure_stereo(x)
    mono = np.mean(sig, axis=1)
    # Clean, centered mono sub foundation
    sub = fft_filter(mono, sr=sr, hp_hz=20.0, lp_hz=sub_split_hz, slope_oct=0.35)

    # Harmonic saturation layer (stereo-capable)
    body_in = fft_filter(sig, sr=sr, hp_hz=45.0, lp_hz=None, slope_oct=0.4)
    sat = np.tanh(drive * (body_in + asymmetry)) - np.tanh(drive * asymmetry)
    # Normalize saturation energy relative to input peak
    sat_norm = np.tanh(drive * (1.0 + asymmetry)) - np.tanh(drive * asymmetry)
    sat = sat / max(abs(sat_norm), 1e-6)

    if grit_mix > 0 and crush_step > 1:
        held = sat.copy()
        idx = (np.arange(held.shape[0]) // crush_step) * crush_step
        held = held[idx]
        # Blend subtle analog-like crackle/alias edge only in mid-bass
        grit = fft_filter(held, sr=sr, hp_hz=140.0, lp_hz=1800.0, slope_oct=0.4)
        sat = sat * (1.0 - grit_mix) + grit * grit_mix * 1.4

    harm = fft_filter(sat, sr=sr, hp_hz=72.0, lp_hz=upper_lp_hz, slope_oct=0.45)
    # Keep low weight focused, widen upper harmonics subtly
    combined = sub * 0.88 + harm * 0.62
    return combined


def pitch_sweep_sine(
    dur_sec: float,
    f_start: float,
    f_end: float,
    curve: float = 2.5,
    sr: int = SR,
    phase0: float = 0.0,
) -> np.ndarray:
    """Phase-continuous exponential pitch sweep sine wave."""
    n = int(round(dur_sec * sr))
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    # Exponential glide shaped by curve
    u = t ** curve
    freqs = f_start * ((f_end / f_start) ** u)
    phase = phase0 + 2.0 * np.pi * np.cumsum(freqs) / sr
    return np.sin(phase)


def multi_stage_pitch_sweep(
    segments: list[Tuple[float, float, float, float]],
    sr: int = SR,
) -> np.ndarray:
    """Concatenate phase-continuous pitch sweeps: [(dur, f0, f1, curve), ...]."""
    parts = []
    phase = 0.0
    for dur, f0, f1, curve in segments:
        n = int(round(dur * sr))
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        u = t ** curve
        freqs = f0 * ((f1 / f0) ** u)
        dphase = 2.0 * np.pi * freqs / sr
        ph = phase + np.cumsum(dphase)
        parts.append(np.sin(ph))
        phase = float(ph[-1]) if n > 0 else phase
    return np.concatenate(parts)


def make_noise(dur_sec: float, color: str = "pink", stereo: bool = True, sr: int = SR, seed: int = 42) -> np.ndarray:
    """Generate deterministic white/pink/brown noise."""
    rng = np.random.default_rng(seed)
    n = int(round(dur_sec * sr))
    ch = 2 if stereo else 1
    white = rng.standard_normal((n, ch))
    if color == "white":
        out = white
    else:
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        freqs[0] = 1.0
        if color == "pink":
            weight = 1.0 / np.sqrt(freqs)
        elif color == "brown":
            weight = 1.0 / freqs
        else:
            raise ValueError(f"Unknown noise color: {color}")
        weight[0] = 0.0
        spec = np.fft.rfft(white, axis=0) * weight[:, None]
        out = np.fft.irfft(spec, n=n, axis=0)
    peak = max(float(np.max(np.abs(out))), 1e-9)
    return ensure_stereo(out / peak)


def time_warp_resample(audio: np.ndarray, speed_curve: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Resample audio along a variable playback speed curve (for JoJo time-stop dive)."""
    y = ensure_stereo(audio)
    n = y.shape[0]
    if n < 4:
        return y
    u = np.linspace(0.0, 1.0, n)
    speeds = np.maximum(0.05, speed_curve(u))
    # Map output frame positions to monotonically increasing source sample positions
    pos = np.cumsum(speeds)
    pos = pos - pos[0]
    max_pos = max(pos[-1], 1e-9)
    src_idx = (pos / max_pos) * (n - 1)
    x_grid = np.arange(n, dtype=np.float64)
    left = np.interp(src_idx, x_grid, y[:, 0])
    right = np.interp(src_idx, x_grid, y[:, 1])
    return np.column_stack((left, right))


def normalize_rms(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    y = ensure_stereo(audio)
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms < 1e-9:
        return y
    return y * (db_to_lin(target_dbfs) / rms)


def normalize_peak(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    y = ensure_stereo(audio)
    pk = float(np.max(np.abs(y)))
    if pk < 1e-9:
        return y
    return y * (db_to_lin(target_dbfs) / pk)


def stereo_widen_high(audio: np.ndarray, sr: int = SR, split_hz: float = 140.0, haas_ms: float = 11.0, mix: float = 0.35) -> np.ndarray:
    """Keep bass strictly mono while giving upper harmonics spacious stereo width."""
    y = ensure_stereo(audio)
    lo = fft_filter(np.mean(y, axis=1), sr=sr, hp_hz=15.0, lp_hz=split_hz, slope_oct=0.4)
    hi = fft_filter(y, sr=sr, hp_hz=split_hz, lp_hz=None, slope_oct=0.4)
    delay = max(1, int(round(haas_ms * 1e-3 * sr)))
    hi_wide = hi.copy()
    if hi.shape[0] > delay:
        hi_wide[delay:, 1] = hi[:-delay, 1] * (1.0 - mix) + hi[delay:, 1] * mix
        hi_wide[:, 0] = hi[:, 0]
        # Invert tiny side component for dramatic surround feel without collapsing mono badly
        mid = 0.5 * (hi[:, 0] + hi_wide[:, 1])
        side = 0.5 * (hi[:, 0] - hi_wide[:, 1]) * (1.0 + mix * 0.65)
        hi_wide = np.column_stack((mid + side, mid - side))
    return lo + hi_wide


def place(canvas: np.ndarray, clip: np.ndarray, start_sec: float, gain_db: float = 0.0, sr: int = SR) -> None:
    """Mix clip into stereo canvas starting at start_sec (supports clipping outside bounds)."""
    y = ensure_stereo(clip) * db_to_lin(gain_db)
    s0 = int(round(start_sec * sr))
    c0 = 0
    if s0 < 0:
        c0 = -s0
        s0 = 0
    if c0 >= y.shape[0] or s0 >= canvas.shape[0]:
        return
    take = min(y.shape[0] - c0, canvas.shape[0] - s0)
    canvas[s0 : s0 + take] += y[c0 : c0 + take]


def cut_with_microfade(audio: np.ndarray, cut_start_sec: float, cut_end_sec: float, fade_ms: float = 2.0, sr: int = SR) -> np.ndarray:
    """Carve an absolute silence gap (audio hit-stop) cleanly with zero clicks."""
    y = ensure_stereo(audio).copy()
    n = y.shape[0]
    s0 = max(0, min(n, int(round(cut_start_sec * sr))))
    s1 = max(s0, min(n, int(round(cut_end_sec * sr))))
    fade = max(1, int(round(fade_ms * 1e-3 * sr)))
    if s0 > 0:
        fi = min(fade, s0)
        y[s0 - fi : s0] *= np.linspace(1.0, 0.0, fi)[:, None]
    y[s0:s1] = 0.0
    if s1 < n:
        fo = min(fade, n - s1)
        y[s1 : s1 + fo] *= np.linspace(0.0, 1.0, fo)[:, None]
    return y
