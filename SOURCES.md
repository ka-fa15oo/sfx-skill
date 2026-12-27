# Sources & Licenses

All audio assets stored in `assets/organic/` are Public Domain or CC0 licensed. No copyrighted anime, film, or game audio is ever used or redistributed.

| Local File | Source | License | Purpose |
| --- | --- | --- | --- |
| `assets/organic/starninjas-clash/sword_clash.{1..10}.ogg` | [OpenGameArt: 20 Sword Sound Effects (Attacks and Clashes) by StarNinjas](https://opengameart.org/content/20-sword-sound-effects-attacks-and-clashes) | CC0 1.0 | 10 real steel sword clash recordings (layered across edge/body/weight in `engine/swords.py` & `razor_flash_cut`) |
| `assets/organic/explosion_pd.ogg` | [Wikimedia Commons: File:Explosion_10.ogg](https://commons.wikimedia.org/wiki/File:Explosion_10.ogg) | Public Domain | Real organic explosion core for Fire Force-inspired v2 Inferno |
| `assets/organic/fire_pd.ogg` | [Wikimedia Commons: File:Dry_grass_burning_in_open_fireplace.ogg](https://commons.wikimedia.org/wiki/File:Dry_grass_burning_in_open_fireplace.ogg) | Public Domain | Real flame roar & ember texture for Inferno explosions and aura charges |
| `assets/organic/storm_thunderbolts_pd.ogg` | [Wikimedia Commons: File:Storm_thunderbolts.ogg](https://commons.wikimedia.org/wiki/File:Storm_thunderbolts.ogg) (PDSounds) | Public Domain | Real thunderbolt cracks, storm rumble, and atmospheric rain bed |
| `assets/organic/howling_wind_cc0.ogg` | [Wikimedia Commons: File:Howling_wind.ogg](https://commons.wikimedia.org/wiki/File:Howling_wind.ogg) | CC0 1.0 | Real howling wind for vacuum buildup, aura charge, and suspense storm beds |
| `assets/organic/rock_debris_pd.ogg` | [Wikimedia Commons: File:Assorted_gravel_rock_and_stones.ogg](https://commons.wikimedia.org/wiki/File:Assorted_gravel_rock_and_stones.ogg) (PDSounds) | Public Domain | Real pitched-down rock/rubble debris for explosions and earth-shatter impacts |
| `assets/organic/crack_debris_pd.ogg` | [Wikimedia Commons: File:Bones_breaking_wood_fire_ice_crackling.ogg](https://commons.wikimedia.org/wiki/File:Bones_breaking_wood_fire_ice_crackling.ogg) (PDSounds) | Public Domain | Real snapping/crackling transient layer for punches, fractures, and electric/fire aura charges |
| `assets/organic/humpback_whale_cc0.ogg` | [Wikimedia Commons: File:Humpbackwhale2.ogg](https://commons.wikimedia.org/wiki/File:Humpbackwhale2.ogg) | CC0 1.0 Universal | Real humpback whale song (primary call) for deep-ocean cinematic profile |
| `assets/organic/humpback_whale_nps_pd.ogg` | [Wikimedia Commons: File:Humpback_whale_moo.ogg](https://commons.wikimedia.org/wiki/File:Humpback_whale_moo.ogg) (U.S. National Park Service, Glacier Bay) | Public Domain (U.S. federal government work) | Real distant answering whale call for v2 deep-ocean showcase |
| `assets/organic/oga/misc1/` | [OpenGameArt: 100 CC0 SFX](https://opengameart.org/content/100-cc0-sfx) by rubberduck | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/misc2/` | [OpenGameArt: 100 CC0 SFX #2](https://opengameart.org/content/100-cc0-sfx-2) by rubberduck | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/water/` | [OpenGameArt: 40 CC0 water / splash / slime SFX](https://opengameart.org/content/40-cc0-water-splash-slime-sfx) by rubberduck | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/break/` | [OpenGameArt: 75 CC0 breaking / falling / hit sfx](https://opengameart.org/content/75-cc0-breaking-falling-hit-sfx) by rubberduck | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/beast1/` | [OpenGameArt: 80 CC0 creature SFX](https://opengameart.org/content/80-cc0-creature-sfx) by rubberduck | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/beast2/` | [OpenGameArt: 80 CC0 creture SFX #2](https://opengameart.org/content/80-cc0-creture-sfx-2) by rubberduck | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/rpg/` | [OpenGameArt: 80 CC0 RPG SFX](https://opengameart.org/content/80-cc0-rpg-sfx) by rubberduck | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/punch/` | [OpenGameArt: 37 hits/punches](https://opengameart.org/content/37-hitspunches) by Independent.nu | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/snow/` | [OpenGameArt: 42 Snow and Gravel Footsteps](https://opengameart.org/content/42-snow-and-gravel-footsteps) by Corsica_S, extracted by Iwan Gabovitch | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |
| `assets/organic/oga/horse/` | [OpenGameArt: Horse Trotting](https://opengameart.org/content/horse-trotting) by EZduzziteh | CC0 1.0 | Used by `engine/pack_real.py` and the `raw` generator |

## DSP-Generated Elements

Vacuum suction curves, audio hit-stops (absolute silence gaps), phase-continuous sub-bass drops, Koyama asymmetric harmonic overdrive, air whooshes, gritty risers, braams, and ocean pressure beds are synthesized procedurally in `engine/dsp.py`, `engine/swords.py`, and `engine/library.py`.
