"""Sword sounds: real CC0 blade contacts for the metal, DSP only for weight, air and space.

What listening taught us (keep these when you change anything):
  - A lone clash reads as "a bell" or "a cymbal". Rhythm is what makes it swords, so judge and
    deliver this family as an exchange of hits, never as one hit.
  - Small knives become swords by stacking slowed copies: ~0.9 edge, ~0.6 blade, ~0.4 mass.
  - Pure synthesis was tried and dropped: few partials = bell, many partials = cymbal.
  - In a blade lock, contacts closer than ~50 ms blur into hiss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from engine.dsp import SR, load_audio_ffmpeg

# speeds of the stacked copies, layer levels in dB, boom = (f_start, f_end, t60, drive)
CHARACTERS: Dict[str, Dict[str, Any]] = {
    "thin": dict(speeds=(.95, .72, None), blade_db=-4, boom=None, boom_db=0, crack_db=-17, room=.9, wet_db=-17, push=1.3, scrape=False,
                 final_mass=((.6, -4),), final_boom=(240, 80, .25, 1.6), final_boom_db=-10),
    "heavy": dict(speeds=(.80, .60, .45), blade_db=0, boom=(210, 62, .22, 2.2), boom_db=-9, crack_db=-9, room=1.1, wet_db=-16, push=1.6, scrape=False,
                  final_mass=((.5, -2), (.36, -3)), final_boom=(220, 50, .6, 2.6), final_boom_db=-4),
    "grinding": dict(speeds=(.85, .66, None), blade_db=-2, boom=(220, 85, .15, 1.6), boom_db=-14, crack_db=-13, room=1.3, wet_db=-14, push=1.4, scrape=True,
                     final_mass=((.5, -2), (.36, -3)), final_boom=(220, 65, .45, 2.0), final_boom_db=-7),
    "anime": dict(speeds=(.85, .55, .38), blade_db=0, boom=(250, 46, .45, 3.2), boom_db=-6, crack_db=-5, room=2.0, wet_db=-11, push=2.1, scrape=False,
                  final_mass=((.5, -2), (.36, -3)), final_boom=(260, 36, 1.3, 3.8), final_boom_db=-4),
}
ALIASES = {"A-ince": "thin", "B-tok": "heavy", "C-surtunen": "grinding", "D-abarti": "anime"}
META = {"source_type": "hybrid", "asset": "starninjas-clash/sword_clash.*.ogg", "license": "CC0 1.0 (StarNinjas, OpenGameArt) + procedural"}

# The approved 9 s exchange: (time, strength, swing before it?)
HITS = [(.60, .70, 1), (1.02, .55, 0), (1.27, .80, 0), (2.02, .75, 1), (2.27, .50, 0), (2.47, .60, 0), (2.66, .85, 0),
        (3.42, .95, 1), (4.62, .60, 1), (4.82, .55, 0), (4.99, .65, 0), (5.14, .60, 0), (5.27, .75, 0), (5.39, .90, 0)]
LOCK = (3.46, .85)
FINAL = 6.55

_RAW: Dict[Tuple[str, int], np.ndarray] = {}


def _db(x: float) -> float:
    return 10 ** (x / 20)


def _butter(x: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    """Causal 2nd-order Butterworth low/high/band-pass, evaluated in the frequency domain."""
    n = 1 << int(np.ceil(np.log2(len(x) + SR // 2)))
    s = 1j * np.tan(np.pi * np.fft.rfftfreq(n))
    s[0] = 1e-9j
    w = lambda f: np.tan(np.pi * f / SR)
    p = w(lo) / s if hi is None else s / w(hi) if lo is None else (s * s + w(lo) * w(hi)) / ((w(hi) - w(lo)) * s)
    h = 1 / (p * p + np.sqrt(2) * p + 1)
    h[-1] = 1 if hi is None else 0
    return np.fft.irfft(np.fft.rfft(x, n) * h, n)[: len(x)]


def _convolve(a: np.ndarray, b: np.ndarray, n_out: int) -> np.ndarray:
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    return np.fft.irfft(np.fft.rfft(a, n) * np.fft.rfft(b, n), n)[:n_out]


def _slow(x: np.ndarray, speed: float) -> np.ndarray:
    """Tape-style slow down: longer and lower, as if the blade were bigger."""
    n = int(np.ceil(len(x) * round(1000 / speed) / 1000))
    return np.fft.irfft(np.fft.rfft(x), n) * (n / len(x))


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.max(np.abs(x)) + 1e-12)


def _env(n: int, attack: float, t60: float) -> np.ndarray:
    t = np.arange(n) / SR
    return np.minimum(1, t / attack) * 10 ** (-3 * t / t60)


def _metal(assets_dir: Path, take: int, speed: float) -> np.ndarray:
    key = (str(assets_dir), take)
    if key not in _RAW:
        m = load_audio_ffmpeg(Path(assets_dir) / "starninjas-clash" / f"sword_clash.{take}.ogg", sr=SR).mean(axis=1)
        e = np.sqrt(np.maximum(0, np.convolve(m ** 2, np.ones(96) / 96, "same")))
        m = m[max(0, int(np.argmax(e > .15 * e.max())) - 96):].copy()
        m[:48] *= np.linspace(0, 1, 48)
        q = int(.55 * len(m))
        m[-q:] *= np.cos(np.linspace(0, np.pi / 2, q)) ** 3  # hides the recording's noise floor
        _RAW[key] = m
    m = _slow(_RAW[key], speed)
    return _butter(m / np.max(np.abs(m)), 180, None)


def _crack(rng: np.random.Generator) -> np.ndarray:
    n = int(.35 * SR)
    x = rng.normal(0, 1, n)
    return _unit(_butter(x, 2500, None) * _env(n, .0002, .035) + _butter(x, 350, 1800) * _env(n, .0005, .13) * 1.6)


def _boom(f0: float, f1: float, t60: float, drive: float) -> np.ndarray:
    n = int(2.2 * SR)
    f = f1 + (f0 - f1) * np.exp(-np.arange(n) / SR / .045)
    return _unit(_butter(np.tanh(np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, .002, t60) * drive), None, 900))


def _swing(rng: np.random.Generator, sec: float) -> np.ndarray:
    n, win, hop = int(sec * SR), 1024, 256
    x = rng.normal(0, 1, n + 2 * win)
    y = np.zeros(n + 2 * win)
    fr, w = np.maximum(np.fft.rfftfreq(win, 1 / SR), 20), np.hanning(win)
    for i in range(0, n + win, hop):
        g = np.exp(-(np.log2(fr / (500 * 8.4 ** min(1, i / n))) * 1.1) ** 2)
        y[i:i + win] += np.fft.irfft(np.fft.rfft(x[i:i + win] * w) * g) * w
    return _unit(y[win // 2: win // 2 + n]) * np.sin(np.pi * np.linspace(0, 1, n) ** 1.6) ** 2


def _room(rng: np.random.Generator, sec: float) -> np.ndarray:
    n = int(sec * 1.2 * SR)
    t = np.arange(n) / SR
    ir = np.zeros((2, n))
    for lo, hi, k in ((120, 500, 1.0), (500, 2000, .9), (2000, 6000, .62), (6000, 14000, .32)):
        for c in (0, 1):
            ir[c] += _butter(rng.normal(0, 1, n), lo, hi) * 10 ** (-3 * t / (sec * k))
    ir = np.pad(ir, ((0, 0), (int(.022 * SR), 0)))
    return ir / np.sqrt((ir ** 2).sum(axis=1, keepdims=True))


class _Stage:
    """Dry bus (never reverberated) + steel bus (sent to the room)."""

    def __init__(self, assets_dir: Path, character: str, seconds: float, seed: int):
        character = ALIASES.get(character, character)
        if character not in CHARACTERS:
            raise ValueError(f"Unknown sword character '{character}'. Choose one of: {list(CHARACTERS)}")
        self.assets, self.c, self.n = Path(assets_dir), CHARACTERS[character], int(seconds * SR)
        self.rng = np.random.default_rng(seed)
        self.dry, self.steel = np.zeros((2, self.n)), np.zeros((2, self.n))
        self.takes: List[int] = []
        while len(self.takes) < 40:  # never the same recording within 3 contacts
            r = int(self.rng.integers(1, 11))
            if r not in self.takes[-3:]:
                self.takes.append(r)

    def put(self, bus: np.ndarray, x: np.ndarray, at: float, gain: float, pan: Any = .5) -> None:
        i = int(at * SR)
        n = min(len(x), self.n - i)
        if n <= 0:
            return
        p = np.broadcast_to(pan, len(x))[:n] * np.pi / 2
        bus[0, i:i + n] += x[:n] * gain * np.cos(p) * 1.414
        bus[1, i:i + n] += x[:n] * gain * np.sin(p) * 1.414

    def metal(self, take: int, speed: float) -> np.ndarray:
        return _metal(self.assets, take, speed)

    def swing(self, at: float, sec: float, gain: float, left: bool) -> None:
        w = _swing(self.rng, sec)
        self.put(self.steel, w, at - sec * .97, gain, np.linspace(.2, .8, len(w)) if left else np.linspace(.8, .2, len(w)))

    def clash(self, at: float, strength: float, j: int, final: bool = False) -> None:
        c, rng = self.c, self.rng
        det, pan, g = rng.uniform(.93, 1.07), rng.uniform(.32, .68), _db(-14 * (1 - strength))
        edge, blade, mass = c["speeds"]
        t1, t2 = self.takes[(2 * j) % 40], self.takes[(2 * j + 1) % 40]
        self.put(self.steel, self.metal(t1, edge * det), at, g, pan)
        self.put(self.steel, self.metal(t2, blade * det), at + .002, g * _db(c["blade_db"]), 1 - pan)
        if mass and (strength > .7 or final):
            self.put(self.steel, self.metal(t1, mass * det), at + .003, g * _db(-2))
        if c["scrape"] and strength > .7:
            self.put(self.steel, self.metal(t2, edge * .8), at + .07, g * _db(-6), 1 - pan)
        self.put(self.dry, _crack(rng), at, g * _db(c["crack_db"]))
        if c["boom"] and strength > .7:
            self.put(self.dry, _boom(*c["boom"]), at, g * _db(c["boom_db"]))
        if final:
            for speed, level in c["final_mass"]:
                self.put(self.steel, self.metal(9, speed), at + .004, _db(level))
            self.put(self.steel, _boom(*c["final_boom"]), at, _db(c["final_boom_db"]))

    def lock(self, at: float, dur: float) -> None:
        t = at + .05
        while t < at + dur:
            q = (t - at) / dur
            x = self.metal(int(self.rng.integers(1, 11)), self.rng.uniform(.40, .62))
            self.put(self.steel, x, t, _db(-19 + 9 * q + self.rng.uniform(-4, 2) + (4 if self.c["scrape"] else 0)), .35 + .3 * q)
            t += self.rng.uniform(.05, .13) * (1.25 - .6 * q)

    def flush(self, ir: np.ndarray) -> np.ndarray:
        wet = np.stack([_convolve(_butter(self.steel[i], 250, None), ir[i], self.n) for i in (0, 1)])
        out = self.dry + self.steel + wet * _db(self.c["wet_db"])
        self.dry[:] = 0
        self.steel[:] = 0
        return out

    def finish(self, y: np.ndarray, fade: float) -> np.ndarray:
        y = np.tanh(y * self.c["push"] * .7)
        f = int(fade * SR)
        y[:, -f:] *= np.cos(np.linspace(0, np.pi / 2, f)) ** 2
        return y.T


def sword_fight(assets_dir: Path, character: str = "anime", seed: int = 7) -> np.ndarray:
    """The approved 9 s exchange: probe, answer, flurry, blade lock, faster flurry, held breath, finisher."""
    s = _Stage(assets_dir, character, 9.0, seed)
    for j, (at, strength, swing) in enumerate(HITS):
        if swing:
            s.swing(at, .26, _db(-13), bool(j % 2))
        s.clash(at, strength, j)
    s.lock(*LOCK)
    ir = _room(s.rng, s.c["room"])
    y = s.flush(ir)
    cut, f = int((FINAL - .42) * SR), int(.09 * SR)
    y[:, cut - f:cut] *= np.cos(np.linspace(0, np.pi / 2, f)) ** 2
    y[:, cut:] = 0
    s.swing(FINAL, .20, _db(-9), True)
    s.clash(FINAL, 1.0, 15, True)
    y += s.flush(ir)
    out = s.finish(y, .6)
    return out * _db(-1.5) / np.max(np.abs(out))


# --- generators for the mixer: (audio, peak_offset_sec, meta) ---------------------------------

def _clip(s: _Stage, anchor: float, duration: float) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    return s.finish(s.flush(_room(s.rng, s.c["room"])), min(.6, duration * .4)), anchor, dict(META)


def sword_clash(assets_dir: Path, duration: float = 2.0, intensity: float = 0.75, character: str = "anime", seed: int = 7,
                final: bool = False, **_: Any) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """One contact. `final` adds the extra mass and low end of a finishing blow."""
    dur = max(duration, 2.4 if final else .8)
    s = _Stage(assets_dir, character, dur, seed)
    s.clash(.01, float(np.clip(intensity, 0, 1)), 0, final)
    return _clip(s, .01, dur)


def sword_swing(assets_dir: Path, duration: float = 0.26, intensity: float = 0.75, character: str = "anime", seed: int = 7,
                pan_dir: str = "lr", **_: Any) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Blade through air. Anchored at its END: give it the same t_hit as the clash it leads into."""
    dur = max(.12, duration)
    s = _Stage(assets_dir, character, dur + .5, seed)
    s.swing(dur, dur, _db(-13 + 8 * (intensity - .5)), pan_dir == "lr")
    return _clip(s, dur, dur + .5)


def sword_lock(assets_dir: Path, duration: float = 0.85, intensity: float = 0.75, character: str = "anime", seed: int = 7,
               **_: Any) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Blades pressed together, growing harder until they break apart. Use t_start."""
    s = _Stage(assets_dir, character, duration + 1.0, seed)
    s.lock(0.0, max(.3, duration))
    a, p, m = _clip(s, 0.0, duration + 1.0)
    return a * _db(8 * (intensity - .75)), p, m


def real_sword_clash(assets_dir: Path, duration: float = 1.4, intensity: float = 0.9, character: str = "anime", seed: int = 42,
                     with_swing: bool = True, idx_a: int | None = None, idx_b: int | None = None,
                     **_: Any) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Stand-alone clash at full level, optionally with its swing and with chosen recordings (1-10)."""
    lead = .24 if with_swing else .05
    dur = max(.8, duration) + lead
    s = _Stage(assets_dir, character, dur, seed)
    s.takes[0], s.takes[1] = idx_a or s.takes[0], idx_b or s.takes[1]
    if with_swing:
        s.swing(lead, .22, _db(-10), True)
    s.clash(lead, 1.0, 0)
    out, hit, meta = _clip(s, lead, dur)
    return out * _db(-1.2) * (.68 + .34 * intensity) / np.max(np.abs(out)), hit, meta


def real_sword_duel(assets_dir: Path, duration: float = 9.0, intensity: float = 0.92, character: str = "anime", seed: int = 7,
                    **_: Any) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """`sword_fight` as a mixer generator, anchored at the finishing blow. Always 9 s: the timing is the approved one."""
    return sword_fight(assets_dir, character, seed) * (.72 + .30 * intensity), FINAL, dict(META)


def fight_cues(hits: Sequence[float], duration: float, character: str = "anime", final: float | None = None,
               locks: Sequence[Tuple[float, float]] = (), accents: Sequence[float] = ()) -> Dict[str, Any]:
    """Contact times seen in the picture -> a cue plan for render_cue_plan / direct_video.py --cues."""
    if character not in CHARACTERS:
        raise ValueError(f"Unknown sword character '{character}'. Choose one of: {list(CHARACTERS)}")
    cues: List[Dict[str, Any]] = []

    def add(kind: str, bus: str, reason: str, **kw: Any) -> None:
        params = {"character": character, "seed": 7 + len(cues), **kw.pop("params", {})}
        cues.append({"id": f"cue_{len(cues) + 1:03d}", "bus": bus, "kind": kind, "source_type": "hybrid", "gain_db": 0.0, "pre_silence_ms": 0,
                     "pre_lap_duck_db": 0.0, "shock_muffle_sec": 0.0, **kw, "params": params, "reason": reason})

    times = sorted(set(float(t) for t in hits) - {final})
    for i, t in enumerate(times):
        gap = t - times[i - 1] if i else 9.0
        last_of_run = i + 1 == len(times) or times[i + 1] - t > .5
        strength = .9 if any(abs(t - a) < .02 for a in accents) else .8 if last_of_run else (.55, .65, .6)[i % 3]
        if gap > .6 and t > .3:
            add("sword_swing", "movement", "swing into a new exchange", t_hit=t, duration=.26, intensity=.6, params={"pan_dir": "rl" if i % 2 else "lr"})
        add("sword_clash", "impact", f"contact at {t:.2f}s", t_hit=t, duration=1.8, intensity=strength)
    for a, b in locks:
        add("sword_lock", "impact", "blades locked", t_start=a, duration=round(b - a, 3), intensity=.75,
            params={"character": {"heavy": "anime", "grinding": "thin"}.get(character, character)})  # only these two locks passed the listening test
    if final is not None:
        # everything stops, then the swing alone breaks the silence
        quiet = int(1000 * min(.22, max(0.0, final - .2 - max([0.0, *times, *(b for _, b in locks)]) - .15)))
        add("sword_swing", "movement", "held breath, then the finishing swing", t_start=round(final - .2, 3), duration=.20, intensity=1.0, pre_silence_ms=quiet)
        add("sword_clash", "impact", "finishing blow", t_hit=final, duration=2.6, intensity=1.0, params={"final": True})
    return {"style": "anime-impact", "duration_sec": duration, "target_lufs": -14.0, "cues": cues}


def _main() -> None:
    from engine.analyze import probe_video
    p = argparse.ArgumentParser(description="Turn sword contact times into cues.json")
    p.add_argument("video")
    p.add_argument("--hits", required=True, help="contact times in seconds, comma separated")
    p.add_argument("--accents", default="", help="which of those are the strong ones")
    p.add_argument("--lock", action="append", default=[], help="blade lock as start-end, repeatable")
    p.add_argument("--final", type=float, help="time of the finishing blow")
    p.add_argument("--character", default="anime", choices=list(CHARACTERS))
    p.add_argument("--out", default="cues.json")
    a = p.parse_args()
    nums = lambda s: [float(x) for x in s.split(",") if x.strip()]
    plan = fight_cues(nums(a.hits), float(probe_video(a.video)["duration_sec"]), a.character, a.final,
                      [tuple(float(v) for v in x.split("-")) for x in a.lock], nums(a.accents))  # type: ignore[misc]
    Path(a.out).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"{len(plan['cues'])} cues -> {a.out}")


if __name__ == "__main__":
    _main()
