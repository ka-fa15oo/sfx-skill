"""Silence-budgeted SFX director (spotter) converting analysis.json -> cues.json.

Supports 4 style profiles:
  - anime-impact      (JoJo / Fire Force high-contrast hits + hit-stop silence + smart organic routing)
  - cinematic-nature  (Organic CC0 beds, breathing space, subtle braams/thumps)
  - suspense          (Gritty risers, frozen void, low dread accents)
  - minimal           (Editorial restraint, soft transitions, speech-friendly)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


STYLE_PROFILES: Dict[str, Dict[str, Any]] = {
    "anime-impact": {
        "max_major_hits_per_10s": 2,
        "min_major_gap_sec": 1.15,
        "pre_silence_ms": 95,
        "pre_lap_duck_db": -9.5,
        "target_lufs": -14.0,
    },
    "cinematic-nature": {
        "max_major_hits_per_10s": 1,
        "min_major_gap_sec": 3.5,
        "pre_silence_ms": 0,
        "pre_lap_duck_db": -4.5,
        "target_lufs": -16.0,
    },
    "suspense": {
        "max_major_hits_per_10s": 2,
        "min_major_gap_sec": 2.4,
        "pre_silence_ms": 75,
        "pre_lap_duck_db": -8.0,
        "target_lufs": -15.5,
    },
    "minimal": {
        "max_major_hits_per_10s": 1,
        "min_major_gap_sec": 3.0,
        "pre_silence_ms": 0,
        "pre_lap_duck_db": -3.5,
        "target_lufs": -16.5,
    },
}


def build_cue_plan(
    analysis: Dict[str, Any],
    style: str = "anime-impact",
    out_json: Path | str | None = None,
) -> Dict[str, Any]:
    if style not in STYLE_PROFILES:
        raise ValueError(f"Unknown style '{style}'. Choose one of: {list(STYLE_PROFILES)}")

    prof = STYLE_PROFILES[style]
    dur = float(analysis["video"]["duration_sec"])
    segments = analysis.get("segments", [])
    flashes = analysis.get("events", {}).get("impact_flashes", [])
    cuts = analysis.get("events", {}).get("scene_cuts", [])
    motion_bursts = analysis.get("events", {}).get("motion_bursts", [])
    cues: List[Dict[str, Any]] = []
    cid = 1

    def add_cue(**kwargs: Any) -> None:
        nonlocal cid
        c = {"id": f"cue_{cid:03d}", **kwargs}
        cid += 1
        cues.append(c)

    # 1) Smart segment-level ambience & organic source routing
    for seg in segments:
        t0, t1 = float(seg["t_start"]), float(seg["t_end"])
        s_dur = max(0.5, t1 - t0)
        mood = seg["mood"]

        if mood == "deep_blue_calm":
            # SMART ORGANIC ROUTING: never synthesize a fake whale — use real CC0 recording!
            add_cue(
                bus="ambience",
                kind="deep_ocean_bed",
                source_type="dsp",
                t_start=round(t0, 3),
                duration=round(s_dur, 3),
                gain_db=-1.0,
                intensity=0.68,
                pre_silence_ms=0,
                pre_lap_duck_db=0.0,
                shock_muffle_sec=0.0,
                params={"seed": 301 + seg["index"]},
                reason=f"deep_blue_calm segment ({t0:.1f}-{t1:.1f}s): underwater pressure bed",
            )
            if s_dur >= 2.8:
                add_cue(
                    bus="ambience",
                    kind="cinematic_whale_call",
                    source_type="cc0_organic",
                    t_start=round(t0 + 0.15, 3),
                    duration=round(min(5.2, s_dur - 0.1), 3),
                    gain_db=0.5,
                    intensity=0.82,
                    pre_silence_ms=0,
                    pre_lap_duck_db=0.0,
                    shock_muffle_sec=0.0,
                    params={"asset": "humpback_whale_cc0.ogg", "pitch_semitones": -2.0, "lp_hz": 2150.0},
                    reason="deep_blue_calm segment: real CC0 humpback whale (zero fake synthesis)",
                )
        elif style == "suspense":
            add_cue(
                bus="ambience",
                kind="deep_ocean_bed",
                source_type="dsp",
                t_start=round(t0, 3),
                duration=round(s_dur, 3),
                gain_db=0.0,
                intensity=0.60,
                pre_silence_ms=0,
                pre_lap_duck_db=0.0,
                shock_muffle_sec=0.0,
                params={"seed": 81 + seg["index"]},
                reason=f"suspense bed for segment {seg['index']}",
            )
        elif style == "minimal":
            # Minimal keeps silence clean; only very gentle air when segment is long
            if s_dur >= 3.0:
                add_cue(
                    bus="ambience",
                    kind="deep_ocean_bed",
                    source_type="dsp",
                    t_start=round(t0, 3),
                    duration=round(s_dur, 3),
                    gain_db=-6.0,
                    intensity=0.40,
                    pre_silence_ms=0,
                    pre_lap_duck_db=0.0,
                    shock_muffle_sec=0.0,
                    params={"seed": 91 + seg["index"]},
                    reason="minimal restrained air bed",
                )
        else:
            # anime-impact or cinematic-nature non-blue segment
            bed_kind = "fire_embers_bed" if mood == "warm_energy" else "deep_ocean_bed"
            add_cue(
                bus="ambience",
                kind=bed_kind,
                source_type="dsp",
                t_start=round(t0, 3),
                duration=round(s_dur, 3),
                gain_db=-1.5 if style == "anime-impact" else -3.5,
                intensity=0.72 if mood == "warm_energy" else 0.58,
                pre_silence_ms=0,
                pre_lap_duck_db=0.0,
                shock_muffle_sec=0.0,
                params={"seed": 11 + seg["index"]},
                reason=f"{mood} segment ({t0:.1f}-{t1:.1f}s)",
            )

    # 2) Budget major hits (impact flashes first, ranked by score)
    max_hits = max(1, int(round((dur / 10.0) * prof["max_major_hits_per_10s"])))
    if style == "anime-impact":
        max_hits = max(max_hits, 3 if dur >= 12.0 else 2)

    placed_major_times: List[float] = []
    # Sort flashes by score descending so the strongest moments get budget first
    ranked_flashes = sorted(flashes, key=lambda x: x["score"], reverse=True)
    selected_flashes = []
    for f in ranked_flashes:
        ft = float(f["t"])
        if len(selected_flashes) >= max_hits:
            break
        if all(abs(ft - pt) >= prof["min_major_gap_sec"] for pt in placed_major_times):
            selected_flashes.append(f)
            placed_major_times.append(ft)
    selected_flashes.sort(key=lambda x: x["t"])

    for idx, f in enumerate(selected_flashes):
        ft = float(f["t"])
        is_global = f.get("kind") == "global"
        pre_sil_ms = int(prof["pre_silence_ms"] if is_global else max(0, prof["pre_silence_ms"] - 30))

        # Helper: check what mood this flash belongs to
        seg_here = next((s for s in segments if s["t_start"] <= ft <= s["t_end"]), None)
        if seg_here and seg_here["mood"] == "deep_blue_calm" and style != "anime-impact":
            continue

        if style == "anime-impact":
            if is_global:
                # Fire Force / Koyama flagship explosion sequence
                if ft >= 0.70:
                    add_cue(
                        bus="movement",
                        kind="vacuum_pull",
                        source_type="hybrid",
                        t_hit=round(ft - pre_sil_ms / 1000.0, 3),
                        duration=0.55,
                        gain_db=-1.0,
                        intensity=0.90,
                        pre_silence_ms=0,
                        pre_lap_duck_db=0.0,
                        shock_muffle_sec=0.0,
                        params={"seed": 23 + idx},
                        reason=f"vacuum suction into {pre_sil_ms}ms hit-stop before global flash at {ft:.2f}s",
                    )
                add_cue(
                    bus="impact",
                    kind="earth_shatter_impact",
                    source_type="hybrid",
                    t_hit=round(ft, 3),
                    duration=3.8,
                    gain_db=0.0,
                    intensity=0.96,
                    pre_silence_ms=pre_sil_ms,
                    pre_lap_duck_db=float(prof["pre_lap_duck_db"]),
                    shock_muffle_sec=2.6,
                    params={"pitch_semitones": -3.5, "drive": 8.8, "seed": 103 + idx},
                    reason=f"global impact_flash (score={f['score']:.2f}) at {ft:.2f}s",
                )
                add_cue(
                    bus="tail",
                    kind="dark_reverb_tail",
                    source_type="hybrid",
                    t_hit=round(ft + 0.015, 3),
                    duration=2.5,
                    gain_db=-2.0,
                    intensity=0.80,
                    pre_silence_ms=0,
                    pre_lap_duck_db=0.0,
                    shock_muffle_sec=0.0,
                    params={"from": "explosion", "reverberance": 88.0, "hp_hz": 120.0, "lp_hz": 6200.0},
                    reason="wide dark stereo tail for explosion",
                )
            else:
                # Localized spike flash -> anime razor flash-cut!
                if ft >= 0.45:
                    add_cue(
                        bus="movement",
                        kind="anime_whoosh",
                        source_type="dsp",
                        t_hit=round(ft - pre_sil_ms / 1000.0 - 0.04, 3),
                        duration=0.25,
                        gain_db=-1.5,
                        intensity=0.82,
                        pre_silence_ms=0,
                        pre_lap_duck_db=0.0,
                        shock_muffle_sec=0.0,
                        params={"pan_dir": "lr", "seed": 202 + idx},
                        reason=f"whoosh into flash-cut at {ft:.2f}s",
                    )
                add_cue(
                    bus="impact",
                    kind="wind_cutter",
                    source_type="dsp",
                    t_hit=round(ft, 3),
                    duration=0.95,
                    gain_db=-0.5,
                    intensity=0.88,
                    pre_silence_ms=pre_sil_ms,
                    pre_lap_duck_db=-7.5,
                    shock_muffle_sec=0.0,
                    params={"seed": 205 + idx},
                    reason=f"local_spike impact_flash (score={f['score']:.2f}) at {ft:.2f}s",
                )
                add_cue(
                    bus="tail",
                    kind="dark_reverb_tail",
                    source_type="dsp",
                    t_hit=round(ft + 0.01, 3),
                    duration=1.1,
                    gain_db=-7.0,
                    intensity=0.65,
                    pre_silence_ms=0,
                    pre_lap_duck_db=0.0,
                    shock_muffle_sec=0.0,
                    params={"from": "blade", "reverberance": 78.0, "hp_hz": 1300.0, "lp_hz": 9500.0},
                    reason="cold icy shimmer tail for razor flash",
                )
        elif style == "suspense":
            if ft >= 1.5:
                add_cue(
                    bus="movement",
                    kind="gritty_riser",
                    source_type="dsp",
                    t_hit=round(ft - pre_sil_ms / 1000.0, 3),
                    duration=1.3,
                    gain_db=-2.0,
                    intensity=0.72,
                    pre_silence_ms=0,
                    pre_lap_duck_db=0.0,
                    shock_muffle_sec=0.0,
                    params={"seed": 311 + idx},
                    reason="suspense riser into reveal",
                )
            add_cue(
                bus="impact",
                kind="cinematic_braam_hit",
                source_type="dsp",
                t_hit=round(ft, 3),
                duration=2.4,
                gain_db=-1.0,
                intensity=0.85,
                pre_silence_ms=pre_sil_ms,
                pre_lap_duck_db=float(prof["pre_lap_duck_db"]),
                shock_muffle_sec=0.0,
                params={"f0_hz": 55.0},
                reason=f"suspense braam at {ft:.2f}s",
            )
        elif style == "cinematic-nature":
            add_cue(
                bus="impact",
                kind="cinematic_braam_hit" if is_global else "subtle_accent_thump",
                source_type="dsp",
                t_hit=round(ft, 3),
                duration=2.2 if is_global else 0.6,
                gain_db=-2.5,
                intensity=0.70,
                pre_silence_ms=0,
                pre_lap_duck_db=float(prof["pre_lap_duck_db"]),
                shock_muffle_sec=0.0,
                params={},
                reason=f"restrained cinematic hit at {ft:.2f}s",
            )
        else:  # minimal
            add_cue(
                bus="impact",
                kind="subtle_accent_thump",
                source_type="dsp",
                t_hit=round(ft, 3),
                duration=0.55,
                gain_db=-3.0,
                intensity=0.55,
                pre_silence_ms=0,
                pre_lap_duck_db=float(prof["pre_lap_duck_db"]),
                shock_muffle_sec=0.0,
                params={},
                reason=f"minimal accent at {ft:.2f}s",
            )

    # 3) Delayed sub slam / motion bursts inside active non-calm segments (respecting silence budget)
    for b_idx, b in enumerate(motion_bursts):
        bt = float(b["t"])
        if any(abs(bt - pt) < 0.72 for pt in placed_major_times):
            continue
        seg_here = next((s for s in segments if s["t_start"] <= bt <= s["t_end"]), None)
        if seg_here and seg_here["mood"] == "deep_blue_calm":
            continue
        if style == "anime-impact":
            # Keep it tight: max 1 delayed slam or whoosh per burst, never spam
            if b["score"] >= 0.024:
                add_cue(
                    bus="impact",
                    kind="cut_slam",
                    source_type="dsp",
                    t_hit=round(bt, 3),
                    duration=1.65,
                    gain_db=-1.5,
                    intensity=0.86,
                    pre_silence_ms=0,
                    pre_lap_duck_db=-6.5,
                    shock_muffle_sec=0.0,
                    params={"drive": 7.0, "f_start": 112.0, "seed": 210 + b_idx},
                    reason=f"delayed/burst sub slam (score={b['score']:.3f}) at {bt:.2f}s",
                )
                placed_major_times.append(bt)
        elif style == "minimal":
            add_cue(
                bus="movement",
                kind="soft_editorial_whoosh",
                source_type="dsp",
                t_hit=round(bt, 3),
                duration=0.35,
                gain_db=-2.0,
                intensity=0.45,
                pre_silence_ms=0,
                pre_lap_duck_db=0.0,
                shock_muffle_sec=0.0,
                params={"seed": 212 + b_idx},
                reason=f"minimal motion transition at {bt:.2f}s",
            )

    # 4) Subtle scene-cut transitions (avoid doubling over major hits or deep-blue calm entries)
    for c_idx, cut in enumerate(cuts):
        ct = float(cut["t"])
        if any(abs(ct - pt) < 0.85 for pt in placed_major_times):
            continue
        next_seg = next((s for s in segments if abs(s["t_start"] - ct) < 0.2), None)
        if next_seg and next_seg["mood"] == "deep_blue_calm":
            # Gentle dive transition into deep underwater calmness (no harsh slam!)
            add_cue(
                bus="movement",
                kind="soft_editorial_whoosh",
                source_type="dsp",
                t_hit=round(ct, 3),
                duration=0.55,
                gain_db=-3.0,
                intensity=0.58,
                pre_silence_ms=0,
                pre_lap_duck_db=0.0,
                shock_muffle_sec=0.0,
                params={"seed": 400 + c_idx},
                reason=f"calm underwater transition cut at {ct:.2f}s",
            )
        elif style == "anime-impact":
            add_cue(
                bus="movement",
                kind="anime_whoosh",
                source_type="dsp",
                t_hit=round(ct, 3),
                duration=0.26,
                gain_db=-4.0,
                intensity=0.68,
                pre_silence_ms=0,
                pre_lap_duck_db=0.0,
                shock_muffle_sec=0.0,
                params={"pan_dir": "rl" if c_idx % 2 else "lr", "seed": 420 + c_idx},
                reason=f"scene_cut transition at {ct:.2f}s",
            )
        else:
            add_cue(
                bus="movement",
                kind="soft_editorial_whoosh",
                source_type="dsp",
                t_hit=round(ct, 3),
                duration=0.38,
                gain_db=-4.5,
                intensity=0.50,
                pre_silence_ms=0,
                pre_lap_duck_db=0.0,
                shock_muffle_sec=0.0,
                params={"seed": 440 + c_idx},
                reason=f"scene_cut transition at {ct:.2f}s",
            )

    # Sort cues cleanly by anchor time for human editing
    cues.sort(key=lambda c: float(c.get("t_hit", c.get("t_start", 0.0))))

    plan = {
        "video": analysis["video"]["path"],
        "duration_sec": dur,
        "style": style,
        "target_lufs": prof["target_lufs"],
        "silence_budget": {
            "max_major_hits_per_10s": prof["max_major_hits_per_10s"],
            "min_major_gap_sec": prof["min_major_gap_sec"],
            "default_pre_silence_ms": prof["pre_silence_ms"],
        },
        "cues": cues,
    }

    if out_json is not None:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return plan
