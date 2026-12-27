# sfx-skill

An agent skill that adds sound effects to a finished video: it plans the silence first, then the hits.

Silence-budgeted, frame-locked **SFX direction** engine & hybrid audio toolkit.

## Philosophy

- **Restraint creates impact:** Quiet moments stay clean so the hit lands with maximum physical weight.
- **Smart source routing:** Pure DSP excels at sub-bass drops, vacuum pulls, audio hit-stops (50–105 ms absolute silence), pitch-dives, and air whooshes. Physical/organic sounds (steel swords, fire, thunder, wind, rock rubble, fracture cracks, whales, explosions) are **never** faked with sine-wave synthesis — they use verified CC0 / Public Domain recordings layered with Koyama-style harmonic overdrive, cinematic EQ, and stereo reverb.
- **Video-first `.mp4` pipeline:** Analyzes real frames (`ffprobe` + `ffmpeg` + NumPy), writes an editable silence-budgeted `cues.json`, mixes across 4 isolated buses (`ambience`, `movement`, `impact`, `tail` + optional source audio), locks each hit's transient peak to the exact video frame, carves pre-hit silence gaps and pre-lap ducking, applies speech protection and post-impact shock muffling, masters to target LUFS (`-1.0 dBTP`), and muxes cleanly with `-c:v copy`.
- **Multi-style profiles:** `anime-impact`, `cinematic-nature`, `suspense`, and `minimal`.

## Install

```bash
git clone https://github.com/ka-fa15oo/sfx-skill ~/.claude/skills/sfx-skill
pip install numpy
brew install ffmpeg sox   # or your package manager
```

Then ask your agent: "add sound effects to this video". The scripts also work on their own.

## Usage

### 1. v2 Studio Hybrid Showcase (6 tracks, real CC0/PD textures)

```bash
python3 scripts/generate_v2_showcase.py
```

Generates 6 48 kHz stereo WAVs + `report.json` in `output/v2-showcase/`:
1. `01_fire_force_v2_inferno.wav` — Real fire bed + wind vacuum → 105 ms silence → crack + real explosion + thunder + rock rubble + fire roar + Koyama dirty sub drop
2. `02_aura_charge_to_earth_shatter.wav` — Real fire + wind + crackle aura charge → 95 ms silence → pitched-down rock avalanche + fracture snap + thunder + sub drop
3. `03_real_steel_anime_duel.wav` — Real CC0 StarNinjas steel sword duel (`anime` character: flurry → 50–130 ms blade lock scrape → held breath → finisher)
4. `04_anime_melee_shock_punch.wav` — Stereo whoosh → 65 ms silence → real fracture snap + 170→30 Hz chest cannon + thunder shock tail
5. `05_storm_suspense_reveal.wav` — Real storm + howling wind → gritty riser → 80 ms silence → dark braam + real thunderbolt roll
6. `06_deep_ocean_whale_v2.wav` — Dual real humpback whales (CC0 primary call + distant Public Domain NPS answering call) + deep ocean pressure bed

### 2. Direct any `.mp4` video

```bash
python3 scripts/direct_video.py input.mp4 \
  --style anime-impact \
  --out output/video_sfx.mp4 \
  --before-after output/video_before_after.mp4 \
  --stems
```

Flags:
- `--style` — `anime-impact` | `cinematic-nature` | `suspense` | `minimal`
- `--analyze-only` — write `analysis.json` and `cues.json` without rendering
- `--cues custom.json` — render a hand-edited or agent-edited cue sheet
- `--stems` — export separate `ambience.wav`, `movement.wav`, `impact.wav`, `tail.wav` stems
- `--before-after ba.mp4` — export sequential `SILENT` → `SFX` comparison MP4 (zero libfreetype/drawtext dependency)

### 3. Sword fights

Four characters: `thin` (light duel), `heavy` (battlefield), `grinding` (blades locked), `anime` (deep bass, long room).
The automatic spotter cannot recognise a sword fight. Watch the frames, note when the blades meet, then:

```bash
python3 -m engine.swords duel.mp4 --hits 0.60,1.02,1.27,2.02 --accents 1.27 --lock 3.46-4.31 --final 6.55 --character anime --out cues.json
python3 scripts/direct_video.py duel.mp4 --cues cues.json --out output/duel_sfx.mp4
```

A single clash reads as a bell, not a sword. Build exchanges with uneven gaps, and hold a short silence before `--final`.

### 4. The big pack: 95 more sounds, 635 raw recordings

Names are `family_take`, picked by ear (`engine/pack.py`, `engine/pack_real.py`):

- `swing`: fast, double, spin
- `draw`: quick, glint
- `step`: vanish, appear, after, slide
- `punch`: jab, heavy, block, barrage
- `fire`: out, ignite, ball, jet
- `bolt`: strike, crackle, far, chain
- `earth`: stomp, crumble, throw, quake
- `wind`: cutter, shock
- `power`: charge, beam, hum
- `time`: stop, resume, rewind, slow
- `drama`: menace, heart, reveal, dread
- `blast`: small, implode
- `cut`: swipe, slam, riser
- `dark`: portal, curse
- `ice`: creep, shatter, spikes
- `water`: big, small, wave, under
- `glass`: break, window, crack, rain
- `foot`: snow, run, wood
- `horse`: trot, gallop, charge, pass
- `beast`: growl, giant
- `fist`: body, face, kick, combo
- `wood`: break, gate, crash
- `chain`: rattle, break, throw
- `armor`: walk, fall, shield
- `slime`: splat, crawl, swallow
- `spell`: volley
- `gong`: reverse
- `army`: march, clash
- `rain`: steady, storm, inside, freeze
- `loot`: coins, lock, page, chest
- `mech`: start, walk

Use the names as `kind` in `cues.json`, for example `fire_ignite` or `time_stop`. `params: {"seed": 5}` gives a new performance of the same sound, `{"pitch": -3}` a bigger one.
Any single recording: `kind: raw` with `params: {"asset": "beast1/roar_02", "pitch": -4}` (files in `assets/organic/oga/`).

```bash
python3 scripts/make_soundboard.py   # writes every sound to output/soundboard/*.wav
```

### 5. Ear tests

`python3 scripts/generate_ear_tests.py` writes 8 WAVs to `output/ear-tests/`: explosion, time stop, flash cut, whale, and the sword fight in all four characters.

## Architecture

- `engine/library.py` — v2 parametric hybrid generators returning `(audio, peak_offset_sec, meta)` with explicit `source_type` (`dsp` / `cc0_organic` / `hybrid`)
- `engine/pack.py`, `engine/pack_real.py` — 95 sounds in 31 families, physical ones cut from the real recordings, plus `raw`
- `engine/swords.py` — the one sword engine: real CC0 steel in 4 characters, clash / swing / lock / full fight, plus the contact-times-to-cues tool
- `engine/analyze.py` — impact flashes (global & local spikes), histogram + chroma-shift scene cuts, motion bursts, color-mood segments, speech-activity mask
- `engine/spotter.py` — silence-budgeted director writing editable `cues.json`
- `engine/mixer.py` — 4-bus mixer, hit-stops, pre-lap ducking, speech protection, shock muffle, two-pass LUFS mastering, `-c:v copy` muxing, QC report
- `engine/dsp.py` — NumPy + FFmpeg + SoX DSP primitives
- `engine/measure.py` — `ebur128` loudness, true peak, LRA, crest factor, silence ratio

## Sources & Licenses

All organic assets in `assets/organic/` are CC0 1.0 or Public Domain. See `SOURCES.md`.

## Requirements

- Python 3.9+ with `numpy`
- `ffmpeg` / `ffprobe`
- `sox`

## Known limits

- The automatic spotter does not recognise sword fights or story beats; an agent or a person has to check the cue times.
- Tested on synthetic demo footage and one short animated film, not on a wide range of real videos.
- The agent cannot hear the mix. Listen before you publish.

Code is MIT. Recordings keep their own CC0 / public domain status.
