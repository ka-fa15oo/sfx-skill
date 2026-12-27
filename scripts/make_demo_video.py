#!/usr/bin/env python3
"""Generate a dark, cinematic 16.0s 1280x720 30fps silent test MP4 with 3 high-contrast scenes.

Scene 1 (0.00 - 7.50s): Inward-pulling ember/energy ring -> 2-frame white impact flash at 4.20s
                        -> expanding fiery shockwave & fading sparks.
Scene 2 (7.50 - 11.20s): Hard cut -> indigo void -> diagonal razor light slash at 8.40s
                         -> suspended glowing rift -> downward shock pulse at 9.60s.
Scene 3 (11.20 - 16.00s): Hard cut -> deep blue underwater light shafts & colossal gliding
                          dark whale silhouette (calm, haunting atmosphere).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

W, H, FPS, DUR = 1280, 720, 30, 16.0
OUT_PATH = Path(__file__).resolve().parent.parent / "output" / "demo" / "demo_silent.mp4"


def _build_grids() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Half-res synthesis upscaled cleanly by ffmpeg keeps generation super fast (~5-8s)
    sw, sh = 640, 360
    x = np.linspace(-1.0, 1.0, sw, dtype=np.float32) * (sw / sh)
    y = np.linspace(-1.0, 1.0, sh, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    rr = np.sqrt(xx ** 2 + yy ** 2)
    ang = np.arctan2(yy, xx)
    return xx, yy, rr, ang


def _whale_mask(xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, scale: float, swim_t: float) -> np.ndarray:
    """Smooth dark silhouette of a colossal humpback whale gliding left -> right."""
    ux = (xx - cx) / scale
    uy = (yy - cy) / scale
    # Gentle tail undulation
    tail_wave = 0.045 * np.sin(swim_t * 1.4 - ux * 2.2) * np.clip((-ux - 0.15) / 0.85, 0.0, 1.0)
    uy = uy - tail_wave

    # Rounded head + tapered torso
    head = ((ux - 0.34) / 0.44) ** 2 + ((uy + 0.01) / 0.165) ** 2
    torso = ((ux + 0.12) / 0.62) ** 2 + ((uy - 0.01) / (0.145 * np.clip(1.0 + ux * 0.45, 0.25, 1.25))) ** 2
    # Fluke (tail fin)
    fluke = ((ux + 0.78) / 0.18) ** 2 + ((np.abs(uy) - 0.09) / 0.14) ** 2
    # Swept pectoral fin
    fx = ux - 0.12 + uy * 0.55
    fy = uy - 0.19
    fin = (fx / 0.16) ** 2 + (fy / 0.24) ** 2

    d = np.minimum.reduce([head, torso, fluke, fin])
    # Soft feathered silhouette edge
    return np.clip((1.05 - d) * 8.0, 0.0, 1.0)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sw, sh = 640, 360
    xx, yy, rr, ang = _build_grids()
    n_frames = int(DUR * FPS)

    rng = np.random.default_rng(42)
    # Deterministic sparks for Scene 1 explosion
    n_sparks = 140
    sp_ang = rng.uniform(0, 2 * np.pi, n_sparks).astype(np.float32)
    sp_spd = rng.uniform(0.35, 1.75, n_sparks).astype(np.float32)
    sp_sz = rng.uniform(0.008, 0.022, n_sparks).astype(np.float32)

    # Floating deep-sea dust motes for Scene 3
    n_motes = 60
    mx0 = rng.uniform(-1.7, 1.7, n_motes).astype(np.float32)
    my0 = rng.uniform(-0.95, 0.95, n_motes).astype(np.float32)

    # Precompute radial vignette
    vig = np.clip(1.0 - 0.28 * (rr ** 2), 0.35, 1.0)

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{sw}x{sh}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-vf",
        f"scale={W}:{H}:flags=lanczos",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        str(OUT_PATH),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    for fi in range(n_frames):
        t = fi / FPS
        rgb = np.zeros((sh, sw, 3), dtype=np.float32)

        if t < 7.50:
            # ================= SCENE 1: CHARGE -> IMPACT FLASH -> SHOCKWAVE =================
            flash_t = 4.20
            # Dark volcanic background with faint warm glow
            rgb[:, :, 0] = 0.045
            rgb[:, :, 1] = 0.022
            rgb[:, :, 2] = 0.028

            if t < flash_t:
                u = t / flash_t
                # Ring pulls inward toward singularity
                ring_r = 1.25 * ((1.0 - u) ** 1.35) + 0.05
                ring_w = 0.04 + 0.06 * (1.0 - u)
                ring = np.exp(-((rr - ring_r) / ring_w) ** 2) * (0.35 + 1.15 * (u ** 1.6))
                # Swirl rays rushing inward
                rays = 0.5 + 0.5 * np.sin(ang * 14.0 + u * 8.0 + rr * 4.0)
                pull = np.exp(-((rr - ring_r * 0.65) / 0.28) ** 2) * rays * (u ** 2.2) * 0.65
                core = np.exp(-(rr / (0.14 + 0.20 * (1.0 - u))) ** 2) * (0.25 + 1.3 * (u ** 3.0))

                heat = ring + pull + core
                rgb[:, :, 0] += heat * 1.15
                rgb[:, :, 1] += heat * 0.42 + core * 0.40
                rgb[:, :, 2] += heat * 0.12 + core * 0.18

                # Tiny dark contraction beat right during 4.10 - 4.20s (visual hit-stop!)
                if t >= 4.10:
                    rgb *= 0.28
            elif t < flash_t + 0.075:
                # 2-frame blinding anime white impact flash!
                rgb[:, :, :] = 0.98
            else:
                dt = t - flash_t
                # Violent fiery shockwave expanding outward
                wave_r = dt * 1.18
                wave = np.exp(-((rr - wave_r) / (0.09 + dt * 0.16)) ** 2) * np.exp(-dt / 1.45)
                inner = np.exp(-(rr / (0.45 + dt * 0.55)) ** 2) * np.exp(-dt / 0.85)
                smoke = np.exp(-(rr / (0.9 + dt * 0.35)) ** 2) * (0.5 + 0.5 * np.sin(ang * 9.0 + rr * 6.0 - dt * 1.5)) * np.exp(-dt / 2.2) * 0.28

                rgb[:, :, 0] += inner * 1.35 + wave * 1.15 + smoke * 0.85
                rgb[:, :, 1] += inner * 0.52 + wave * 0.38 + smoke * 0.20
                rgb[:, :, 2] += inner * 0.16 + wave * 0.10 + smoke * 0.08

                # Flying sparks
                for j in range(n_sparks):
                    sx = float(np.cos(sp_ang[j]) * sp_spd[j] * dt)
                    sy = float(np.sin(sp_ang[j]) * sp_spd[j] * dt)
                    if -1.85 <= sx <= 1.85 and -1.05 <= sy <= 1.05:
                        fade = float(np.exp(-dt / 1.55))
                        spot = np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (sp_sz[j] ** 2))) * fade
                        rgb[:, :, 0] += spot * 1.0
                        rgb[:, :, 1] += spot * 0.55
                        rgb[:, :, 2] += spot * 0.18

                # Subtle camera shake decay on colors (slight radial vignette)
                rgb *= vig[:, :, None]

        elif t < 11.20:
            # ================= SCENE 2: INDIGO VOID -> RAZOR SLASH -> DELAYED DROP =================
            lt = t - 7.50
            rgb[:, :, 0] = 0.025
            rgb[:, :, 1] = 0.022
            rgb[:, :, 2] = 0.075

            # Faint diagonal rift axis
            dist_line = np.abs(yy - 0.36 * xx)

            if lt < 0.84:
                # Tense calm indigo void with tiny glint building
                glint = np.exp(-(rr / 0.12) ** 2) * (lt / 0.84) * 0.25
                rgb[:, :, 1] += glint * 0.7
                rgb[:, :, 2] += glint * 1.2
            elif lt < 1.00:
                # Razor light flash slashing straight across the screen!
                u = (lt - 0.84) / 0.16
                head_x = -2.2 + 4.4 * u
                mask_trail = np.clip((head_x - xx) * 6.0, 0.0, 1.0)
                blade = np.exp(-(dist_line / (0.018 + 0.03 * (1.0 - u))) ** 2) * mask_trail
                glow = np.exp(-(dist_line / 0.18) ** 2) * mask_trail * 0.65
                rgb[:, :, 0] += blade * 1.05 + glow * 0.35
                rgb[:, :, 1] += blade * 1.10 + glow * 0.72
                rgb[:, :, 2] += blade * 1.20 + glow * 1.15
                if 0.89 <= lt <= 0.96:
                    # Crisp brief spike peak for analyzer
                    rgb += 0.32 * np.exp(-(dist_line / 0.35) ** 2)[:, :, None]
            elif lt < 2.10:
                # Suspended glowing crack hanging in silence ("did it cut?")
                fade = np.exp(-(lt - 1.00) / 1.8)
                crack = np.exp(-(dist_line / 0.016) ** 2) * fade
                halo = np.exp(-(dist_line / 0.14) ** 2) * fade * 0.32
                rgb[:, :, 0] += crack * 0.80 + halo * 0.22
                rgb[:, :, 1] += crack * 0.95 + halo * 0.55
                rgb[:, :, 2] += crack * 1.15 + halo * 0.95
            else:
                # Delayed heavy shock split / drop at 9.60s (lt = 2.10s)
                dt = lt - 2.10
                crack_w = 0.018 + dt * 0.32
                band = np.exp(-(dist_line / crack_w) ** 2) * np.exp(-dt / 0.95)
                pulse = np.exp(-(rr / (0.28 + dt * 0.9)) ** 2) * np.exp(-dt / 0.65)
                rgb[:, :, 0] += band * 0.65 + pulse * 0.95
                rgb[:, :, 1] += band * 0.85 + pulse * 0.42
                rgb[:, :, 2] += band * 1.25 + pulse * 1.10

            rgb *= vig[:, :, None]

        else:
            # ================= SCENE 3: DEEP BLUE OCEAN & GLIDING WHALE SILHOUETTE =================
            lt = t - 11.20
            # Vertical deep-sea gradient (brighter surface blue-teal above, abyssal dark below)
            grad_y = np.clip((1.0 - yy) * 0.5, 0.0, 1.0)
            rgb[:, :, 0] = 0.012 + 0.032 * (grad_y ** 1.6)
            rgb[:, :, 1] = 0.048 + 0.185 * (grad_y ** 1.4)
            rgb[:, :, 2] = 0.115 + 0.340 * (grad_y ** 1.2)

            # Slow volumetric underwater god-rays from top
            shafts = (
                0.5
                + 0.5 * np.sin((xx + 0.35 * yy) * 5.2 + lt * 0.35)
            ) ** 3.2
            shaft_env = np.clip(grad_y ** 1.15, 0.0, 1.0) * shafts * 0.22
            rgb[:, :, 0] += shaft_env * 0.28
            rgb[:, :, 1] += shaft_env * 0.78
            rgb[:, :, 2] += shaft_env * 1.0

            # Gentle drifting marine dust motes
            for j in range(n_motes):
                dx = float(mx0[j] + 0.025 * lt)
                dy = float(my0[j] - 0.012 * np.sin(lt * 0.7 + j))
                if -1.8 <= dx <= 1.8 and -1.0 <= dy <= 1.0:
                    mote = np.exp(-(((xx - dx) ** 2 + (yy - dy) ** 2) / (0.012 ** 2))) * 0.25
                    rgb[:, :, 1] += mote * 0.7
                    rgb[:, :, 2] += mote * 0.9

            # Colossal dark whale silhouette gliding majestically
            cx = -0.65 + (lt / 4.8) * 1.15
            cy = 0.06 + 0.03 * np.sin(lt * 0.8)
            wm = _whale_mask(xx, yy, cx=cx, cy=cy, scale=0.88, swim_t=lt)
            # Keep slight blue atmospheric haze over silhouette so it feels huge & distant
            rgb[:, :, 0] = rgb[:, :, 0] * (1.0 - wm * 0.86) + 0.010 * wm * 0.86
            rgb[:, :, 1] = rgb[:, :, 1] * (1.0 - wm * 0.82) + 0.032 * wm * 0.82
            rgb[:, :, 2] = rgb[:, :, 2] * (1.0 - wm * 0.76) + 0.070 * wm * 0.76

            rgb *= vig[:, :, None]

        # Subtle fade-in at start & fade-out at end
        if t < 0.25:
            rgb *= t / 0.25
        elif t > DUR - 0.45:
            rgb *= max(0.0, (DUR - t) / 0.45)

        frame_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        proc.stdin.write(frame_u8.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")
    print(f"Generated silent demo video: {OUT_PATH}")


if __name__ == "__main__":
    main()
