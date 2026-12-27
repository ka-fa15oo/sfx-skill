---
name: sfx-skill
description: Directs and mixes sound effects for a finished video. Reads the frames, plans where silence, ambience and hits belong, builds the sounds from CC0 / public domain recordings plus synthesis, locks each hit to its frame and muxes the result back into the MP4. Use for "add sound effects to this video", "sound design", "SFX", "anime impact", "sword fight sounds", "make this hit harder", "this video feels silent". Not for music, voiceover or transcription.
---

# sfx-skill

Restraint creates impact. Quiet moments stay clean so the one hit that matters lands.

Run every command from this folder, and create the output folder first (`mkdir -p work`). Requires Python 3.9+ with `numpy`, `ffmpeg`, `ffprobe` and `sox`.

## Workflow

1. **Watch first.** Extract frames and note what physically happens and when. The spotter finds flashes, scene cuts and motion bursts; it does not understand the story.
2. **Plan.** Pick a style and write the plan without rendering:
   ```bash
   python3 scripts/direct_video.py input.mp4 --style anime-impact --analyze-only --out work/out.mp4
   ```
   Styles: `anime-impact`, `cinematic-nature`, `suspense`, `minimal`.
3. **Edit `cues.json`.** Remove hits nothing on screen explains, fix times against the frames, choose better sounds. This step makes the difference.
4. **Render.**
   ```bash
   python3 scripts/direct_video.py input.mp4 --cues work/cues.json --out work/out.mp4 --before-after work/before_after.mp4
   ```
5. **Check.** Read `qc_report.json` (loudness, true peak), then have a person listen. You cannot hear the result, so never claim that it sounds good.

## Cues

Each cue has a `bus` (`ambience`, `movement`, `impact`, `tail`), a `kind` (the sound), `t_hit` for a hit or `t_start` for a bed, `duration`, `gain_db`, `intensity`, `pre_silence_ms` and `params`.

- 95 picked sounds in 31 families, such as `fire_ignite`, `glass_break`, `time_stop`, `beast_growl`. Full list in `README.md`.
- `params: {"seed": 5}` gives another take of the same sound, `{"pitch": -3}` a bigger one.
- `kind: raw` with `params: {"asset": "beast1/roar_02"}` plays one of 635 recordings in `assets/organic/oga/`.

## Sword fights

The spotter cannot recognise blade contact. Read the contact times from the frames:

```bash
python3 -m engine.swords duel.mp4 --hits 0.60,1.02,1.27 --accents 1.27 --lock 3.46-4.31 --final 6.55 --character anime --out work/cues.json
```

Characters: `thin`, `heavy`, `grinding`, `anime`. A single clash reads as a bell, so build exchanges with uneven gaps.

## Rules learned by ear

- Before a big hit: pull the sound away, hold 50-105 ms of real silence, then hit once.
- Every sound needs a visible or clearly off-screen physical cause.
- Never synthesise organic sounds (fire, ice, animals, steel). Use the recordings.
- One strong hit beats several stacked ones. Leave room between major hits.
- Do not add audio taken from films, anime or games. Any new recording needs a clear licence and a row in `SOURCES.md`.
