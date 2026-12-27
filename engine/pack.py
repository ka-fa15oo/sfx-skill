"""The big pack, part 1 (part 2 is pack_real.py). Anything physical is cut from a real recording; code adds air, weight and space.

PACK[family][take] = function(kit) -> hit time in seconds. `render(assets, "fire_ignite", seed=1, pitch=0)` returns
(audio, hit, meta). A new `seed` gives a different performance, `pitch` (semitones) a bigger or smaller one.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np

from engine.dsp import SR, load_audio_ffmpeg
from engine.swords import _boom, _butter, _convolve, _crack, _db, _env, _metal, _room, _slow, _unit

FILES = {"crack": "crack_debris_pd", "rock": "rock_debris_pd", "storm": "storm_thunderbolts_pd", "fire": "fire_pd",
         "blast": "explosion_pd", "wind": "howling_wind_cc0"}
HITS = {"crack": (6.0, 10.25, 12.95, 19.75, 21.55, 24.5, 25.95, 28.15, 43.2, 44.3, 51.7, 69.15),
        "rock": (.6, 6.15, 6.75, 8.7, 12.65, 17.4, 25.55, 26.9, 37.3, 42.3, 48.4, 55.0),
        "storm": (6.25, 35.95, 52.9, 67.95, 88.45, 92.3, 111.1, 158.4)}
_CACHE: Dict[str, np.ndarray] = {}


class Kit:
    def __init__(self, assets: Path, seed: int):
        self.a, self.rng, self.y = Path(assets), np.random.default_rng(seed), np.zeros((2, 14 * SR))

    # --- material -------------------------------------------------------------------------
    def _src(self, name: str) -> np.ndarray:
        key = f"{self.a}/{name}"
        if key not in _CACHE:
            _CACHE[key] = load_audio_ffmpeg(self.a / f"{FILES[name]}.ogg", sr=SR).mean(axis=1)
        return _CACHE[key]

    def hit(self, name: str, i: int | None = None, sec: float = .5, speed: float = 1.0, lo: float | None = 80, hi: float | None = None) -> np.ndarray:
        """One real impact, trimmed to its onset."""
        ts = HITS.get(name, (.0,))
        t = ts[int(self.rng.integers(len(ts))) if i is None else i % len(ts)]
        x = self._src(name)
        x = x[int(max(0, t - .1) * SR): int((t + .35 + sec * speed + .1) * SR)]
        e = np.sqrt(np.maximum(0, np.convolve(x ** 2, np.ones(96) / 96, "same")))
        k = int(np.argmax(e[: int(.6 * SR)]))
        early = np.nonzero(e[: k + 1] < .15 * e[k])[0]
        x = x[max(0, (early[-1] if len(early) else 0) - 48):][: int(sec * speed * SR)].copy()
        x[:48] *= np.linspace(0, 1, 48)
        return self.tone(_unit(_slow(x * np.cos(np.linspace(0, np.pi / 2, len(x))) ** 2, speed)), lo, hi)

    def tex(self, name: str, sec: float, speed: float = 1.0, at: float | None = None, lo: float | None = 60, hi: float | None = None) -> np.ndarray:
        """A continuous stretch of a recording at even level."""
        x = self._src(name)
        n = min(int(sec * speed * SR), len(x) - 1)
        i = int(self.rng.integers(0, max(1, len(x) - n))) if at is None else int(at * SR)
        x = _slow(x[i:i + n], speed)[: int(sec * SR)]
        x = np.resize(x, int(sec * SR))
        return self.tone(x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * .25, lo, hi)

    def metal(self, take: int, speed: float, sec: float = 2.0) -> np.ndarray:
        x = _metal(self.a, take, speed)[: int(sec * SR)].copy()
        return x * np.cos(np.linspace(0, np.pi / 2, len(x)))

    def f(self, name: str, speed: float = 1.0, lo: float | None = 50, hi: float | None = None, sec: float | None = None, trim: bool = True) -> np.ndarray:
        """One file of assets/organic/oga, e.g. f("water/splash_04"). A trailing * picks one take at random."""
        root = self.a / "oga"
        if name.endswith("*"):
            c = sorted(root.glob(name))
            path = c[int(self.rng.integers(len(c)))]
        else:
            path = next(root.glob(name + ".*"))
        key = str(path)
        if key not in _CACHE:
            _CACHE[key] = load_audio_ffmpeg(path, sr=SR).mean(axis=1)
        x = _CACHE[key]
        if trim:
            e = np.sqrt(np.maximum(0, np.convolve(x ** 2, np.ones(96) / 96, "same")))
            x = x[max(0, int(np.argmax(e > .15 * e.max())) - 48):]
        x = _slow(x, speed)[: int(sec * SR) if sec else None].copy()
        i, o = min(48, len(x)), min(int(.02 * SR), len(x) // 3)
        x[:i] *= np.linspace(0, 1, i)
        x[-o:] *= np.linspace(1, 0, o)
        return self.tone(_unit(x), lo, hi)

    def loop(self, name: str, sec: float, speed: float = 1.0, lo: float | None = 50, hi: float | None = None) -> np.ndarray:
        """A looped recording, cross-faded so the seam is not heard."""
        x, n, c = self.f(name, speed, lo, hi, trim=False), int(sec * SR), int(.25 * SR)
        y, i, w = np.zeros(n + len(x)), 0, np.ones(len(x))
        w[:c], w[-c:] = np.sin(np.linspace(0, np.pi / 2, c)), np.cos(np.linspace(0, np.pi / 2, c))
        while i < n:
            y[i:i + len(x)] += x * w
            i += len(x) - c
        return _unit(y[c // 2: n + c // 2] if len(y) >= n + c // 2 else y[:n])

    @staticmethod
    def tone(x: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
        x = _butter(x, lo, None) if lo else x
        return _butter(x, None, hi) if hi else x

    def air(self, sec: float, f0: float, f1: float, q: float = 1.1, peak: float = .7, src: np.ndarray | None = None) -> np.ndarray:
        """Moving band of air: noise (or a recording) through a gliding filter."""
        n, w = int(sec * SR), 1024
        x = self.rng.normal(0, 1, n + 2 * w) if src is None else np.pad(np.resize(src, n), w)
        y, win, fr = np.zeros(n + 2 * w), np.hanning(w), np.maximum(np.fft.rfftfreq(w, 1 / SR), 20)
        for i in range(0, n + w, 256):
            g = np.exp(-(np.log2(fr / (f0 * (f1 / f0) ** min(1, i / n))) * q) ** 2)
            y[i:i + w] += np.fft.irfft(np.fft.rfft(x[i:i + w] * win) * g) * win
        u = np.linspace(0, 1, n)
        return _unit(y[w // 2: w // 2 + n]) * np.sin(np.pi * u ** (np.log(.5) / np.log(peak))) ** 2

    def buzz(self, sec: float, f0: float, f1: float, dirt: float = 3.0, hi: float = 1800) -> np.ndarray:
        """Unstable, dirty electrical/energy tone. Never a clean glide: that sounds like a cartoon whistle."""
        n = int(sec * SR)
        wob = np.interp(np.arange(n), np.arange(0, n + 1200, 1200), self.rng.normal(0, .035, n // 1200 + 2)[: len(np.arange(0, n + 1200, 1200))])
        ph = np.cumsum(f0 * (f1 / f0) ** np.linspace(0, 1, n) * (1 + wob)) / SR
        x = sum((2 * ((ph * d) % 1) - 1) for d in (1, 1.007, .5)) / 3
        x *= .6 + .4 * _unit(_butter(self.rng.normal(0, 1, n), None, 40))
        return _unit(_butter(_butter(np.tanh(x * dirt), None, hi), 40, None))

    def arcs(self, sec: float, rate: float) -> np.ndarray:
        """Electric arcs: irregular bursts of sharp ticks."""
        n = int(sec * SR)
        x, t = np.zeros(n), 0.0
        while t < sec - .06:
            m, r = int(self.rng.uniform(.015, .06) * SR), self.rng.uniform(70, 190)
            gate = ((np.arange(m) * r / SR) % 1 < .28) * self.rng.uniform(.3, 1)
            i = int(t * SR)
            x[i:i + m] += self.rng.normal(0, 1, m) * gate * np.linspace(1, .2, m)
            t += self.rng.exponential(1 / rate) + .01
        return _unit(_butter(x, 1100, 9000))

    # --- placing --------------------------------------------------------------------------
    def put(self, x: np.ndarray, at: float, db: float = 0, pan: Any = .5) -> None:
        i = int(at * SR)
        if i < 0:
            x, i = x[-i:], 0
        n = min(len(x), self.y.shape[1] - i)
        p = np.linspace(pan[0], pan[1], len(x))[:n] if isinstance(pan, tuple) else np.full(n, pan)
        self.y[0, i:i + n] += x[:n] * _db(db) * np.cos(p * np.pi / 2) * 1.414
        self.y[1, i:i + n] += x[:n] * _db(db) * np.sin(p * np.pi / 2) * 1.414

    def boom(self, at: float, f0: float = 200, f1: float = 45, t60: float = .5, drive: float = 2.5, db: float = 0) -> None:
        self.put(_boom(f0, f1, t60, drive), at, db)

    def snap(self, at: float, db: float = 0) -> None:
        self.put(_crack(self.rng), at, db)

    def room(self, sec: float, db: float, lo: float = 200) -> None:
        ir = _room(self.rng, sec)
        end = int(np.nonzero(np.abs(self.y).max(axis=0) > 1e-6)[0][-1]) + 1
        n = min(end + ir.shape[1], self.y.shape[1])
        self.y[:, :n] += np.stack([_convolve(_butter(self.y[c, :end], lo, None), ir[c], n) for c in (0, 1)]) * _db(db)

    def shape(self, *points: Tuple[float, float]) -> None:
        """Level envelope over everything placed so far: (seconds, gain)."""
        self.y *= np.interp(np.arange(self.y.shape[1]) / SR, *zip(*points))


def rise(x: np.ndarray, p: float = 2.0) -> np.ndarray:
    return x * np.linspace(0, 1, len(x)) ** p


def fall(x: np.ndarray, p: float = 2.0) -> np.ndarray:
    return x * np.linspace(1, 0, len(x)) ** p


def swell(x: np.ndarray) -> np.ndarray:
    return x * np.sin(np.linspace(0, np.pi, len(x)))


# === families ============================================================================
def swing_fast(k):  k.put(k.air(.20, 900, 5200, peak=.75), 0, 0, (.15, .85)); k.room(.5, -20); return .15
def swing_double(k):
    k.put(k.air(.19, 800, 4300, peak=.75), 0, -2, (.1, .8)); k.put(k.air(.24, 600, 5200, peak=.75), .21, 0, (.9, .15)); k.room(.6, -19); return .39
def swing_spin(k):
    t = 0.0
    for i in range(6):
        d = .30 - .032 * i; k.put(k.air(d, 260 + 60 * i, 1500 + 420 * i, peak=.6), t, -9 + 1.8 * i, (.1, .9) if i % 2 else (.9, .1)); t += d * .72
    k.room(.7, -18); return t

def draw_quick(k):
    k.put(rise(k.metal(4, .9, .35)[::-1], 2.5), 0, -3, (.3, .6)); k.put(k.air(.3, 1500, 6500, peak=.85), .03, -10)
    k.put(k.metal(7, 1.15, 1.6), .33, -2, .6); k.put(k.metal(2, .8, 1.2), .333, -7, .4); k.room(1.2, -15); return .33
def draw_glint(k):
    k.put(rise(k.metal(8, 1.7, .5)[::-1], 3), 0, -6, (.2, .7)); k.put(k.metal(8, 1.9, 1.3), .5, -4, .7); k.put(k.metal(6, 1.45, 1.6), .502, -8, .35); k.room(2.2, -9, 900); return .5

def step_vanish(k):
    k.put(k.hit("rock", 3, .14, 1.1, 200), 0, -7); k.put(k.air(.16, 500, 7000, peak=.6), .01, 0, (.5, .95)); k.boom(0, 150, 60, .08, 1.5, -6); k.room(.4, -20); return .01
def step_appear(k):
    k.put(rise(k.air(.22, 6000, 700, peak=.9), .8), 0, -3, (.95, .5)); k.snap(.21, -9); k.boom(.21, 170, 55, .14, 2, -3); k.put(k.hit("rock", 5, .5, .9, 250, 6000), .22, -9); k.room(.6, -17); return .21
def step_after(k):
    for i in range(4): t = .13 * i; k.put(k.air(.11, 900 + 500 * i, 4200, peak=.6), t, -7 + 2 * i, (.05, .4) if i % 2 else (.95, .6)); k.boom(t + .05, 190, 80, .06, 1.4, -10)
    k.room(.6, -14); return .45
def step_slide(k):
    k.put(k.hit("rock", 0, .2, .9, 120), 0, -4); k.put(fall(k.air(.7, 2600, 500, .8, .25, k.tex("rock", .7, 1.0, 26.6))), .02, 0, (.25, .75)); k.put(k.air(.5, 1200, 350, peak=.3), 0, -10); k.room(.5, -20); return .02

def _punch(k, t, w, i, db=0):
    k.put(k.hit("crack", i, .16, .75, 150, 3800), t, db - 2, k.rng.uniform(.4, .6)); k.put(k.hit("rock", i, .12, .7, 90, 1500), t, db - 4); k.boom(t, 170 + 60 * w, 60 - 22 * w, .10 + .35 * w, 1.6 + 2 * w, db - 3 + 3 * w); k.snap(t, db - 15 + 6 * w)
def punch_jab(k):  k.put(k.air(.12, 500, 2400, peak=.8), 0, -11); _punch(k, .10, .1, 5); k.room(.35, -20); return .10
def punch_heavy(k):
    k.put(k.air(.26, 200, 1500, peak=.85), 0, -8); _punch(k, .24, 1, 9); k.put(k.hit("storm", 4, 1.4, .8, 40, 900), .25, -8); k.put(k.hit("rock", 9, .9, .8), .30, -13); k.room(1.2, -15); return .24
def punch_block(k):
    k.put(k.hit("rock", 10, .22, .6, 70, 900), 0, 0); k.put(k.hit("crack", 3, .09, .6, 120, 1500), 0, -5); k.boom(0, 140, 65, .16, 1.8, -2); k.put(k.air(.25, 700, 200, peak=.2), .01, -13); k.room(.4, -19); return .002

def _flame(k, sec, speed=.6, hi=5200):
    x = k.tex("fire", sec, speed, lo=70, hi=hi); n = len(x)
    roar = _butter(k.rng.normal(0, 1, n), 70, 650) * (.55 + .45 * np.clip(_unit(_butter(k.rng.normal(0, 1, n), None, 9)) * 1.6 + .3, -.8, 1))
    return _unit(np.tanh(x * 2.2) * .6 + _unit(roar) * .75)
def fire_out(k):
    k.put(fall(_flame(k, .35), .6), 0, -4); k.put(fall(k.air(1.3, 5200, 1500, .8, .08), 1.2), .25, 0, (.4, .6)); k.boom(.25, 110, 50, .12, 1.4, -7); k.put(fall(k.tex("fire", 1.6, 1.0)), .3, -10); k.room(.7, -19); return .25

def bolt_strike(k):
    k.put(k.arcs(.18, 40), 0, -9); k.snap(.17, 1); k.put(k.hit("crack", 9, .3, 1.1, 300), .17, -2); k.put(k.hit("storm", 4, 3.2, .85, 35), .175, 0); k.boom(.17, 260, 38, .7, 3.2, -4); k.put(fall(k.arcs(.7, 22)), .2, -11); k.room(1.8, -15); return .17
def bolt_crackle(k):
    k.put(k.arcs(1.8, 26), 0, 0, (.2, .8)); k.put(k.arcs(1.8, 14), 0, -4, (.8, .3)); k.put(k.buzz(1.8, 96, 104, 4, 2600), 0, -15); k.shape((0, .5), (.5, 1), (1.4, .8), (1.85, 0)); k.room(.5, -19); return .5
def bolt_far(k):  k.put(k.hit("storm", 5, 4.5, .7, 30, 700), 0, 0, (.3, .7)); k.put(k.hit("storm", 1, 3, .6, 30, 300), .7, -5, .7); k.room(2.8, -9, 60); return .05


def earth_stomp(k):
    k.boom(0, 170, 36, .7, 3, 0); k.put(k.hit("rock", 10, .8, .6, 50), 0, -1); k.put(k.hit("crack", 5, .25, .6, 100, 3000), 0, -5); k.put(fall(k.tex("rock", 1.6, .8, 48.3)), .08, -9); k.room(1.1, -16); return .002
def earth_crumble(k):
    for i in range(26): t = 2.0 * k.rng.random() ** 1.3; k.put(k.hit("rock", None, k.rng.uniform(.15, .5), k.rng.uniform(.5, 1.1), 60), t, -3 - 5 * t + k.rng.uniform(-8, 0), k.rng.random())
    k.put(fall(_butter(k.tex("rock", 2.6, .5), None, 500)), 0, -5); k.room(1.0, -17); return .05
def earth_throw(k):
    k.put(rise(k.tex("rock", .5, .7, 42.1)), 0, -6); k.put(k.air(.45, 140, 800, .9, .6), .4, -2, (.1, .9)); k.put(k.hit("rock", 11, .9, .55, 50), .82, 0, .8); k.boom(.82, 170, 42, .45, 2.6, -2); k.put(k.hit("crack", 9, .3, .7), .82, -6, .8); k.put(fall(k.tex("rock", 1.2, 1.0, 54.9)), .87, -11, .75); k.room(1.1, -16); return .82
def earth_quake(k):
    n = int(3.2 * SR); r = _butter(k.rng.normal(0, 1, n), 24, 95) * (.6 + .4 * _unit(_butter(k.rng.normal(0, 1, n), None, 7))); k.put(np.tanh(_unit(r) * 2.4), 0, 0); k.put(k.tex("rock", 3.2, .45, hi=900), 0, -2, (.3, .7))
    for t in (.5, 1.1, 1.5, 2.1): k.put(k.hit("rock", None, .7, .5, 50), t, -4, k.rng.random())
    k.shape((0, 0), (.6, .8), (1.7, 1), (3.2, 0)); k.room(1.2, -17); return 1.5

def wind_cutter(k):
    k.put(k.air(.13, 1200, 7500, 1.2, .7), 0, 0, (.2, .6)); k.put(fall(k.air(.7, 3800, 700, 1, .15, k.tex("wind", .7, 1.6))), .09, -2, (.5, .98)); k.put(k.metal(8, 1.6, .4), .10, -17); k.room(.9, -16); return .10
def wind_shock(k):
    k.boom(0, 190, 34, .8, 3, 0); k.snap(0, -8); k.put(fall(k.air(1.5, 1900, 160, .7, .12, k.tex("wind", 1.5, .8)), 1.2), .01, 1); k.put(fall(k.air(1.0, 3500, 300, .9, .1)), .01, -7); k.room(1.6, -14); return .002

def power_charge(k):
    k.put(rise(k.buzz(2.2, 55, 130, 4, 1500), 1.6), 0, -4); k.put(rise(k.arcs(2.2, 20), 2), 0, -8, (.2, .8)); k.put(rise(_flame(k, 2.2), 1.5), 0, -4); k.put(rise(k.air(2.2, 200, 2600, .8, .95, k.tex("wind", 2.2)), .5), 0, -5); k.shape((0, 1), (2.17, 1), (2.2, 0)); return 2.2
def power_beam(k):
    k.put(rise(k.air(.3, 600, 4200, .9, .95)), 0, -7); x = np.tanh(k.buzz(2.0, 78, 70, 6, 3400) + .8 * _flame(k, 2.0, .9, 7000)); k.put(x, .3, -1, .4); k.put(np.tanh(1.4 * k.buzz(2.0, 117, 104, 5, 2800)), .3, -6, .7); k.boom(.3, 260, 42, .6, 3.5, 1); k.snap(.3, -5)
    k.shape((0, 1), (1.7, 1), (2.35, 0)); k.room(1.4, -15); return .3
def power_hum(k):
    k.put(k.buzz(3.0, 62, 62, 2.4, 700), 0, 0, .4); k.put(k.buzz(3.0, 93, 93, 2, 900), 0, -6, .65); k.put(k.arcs(3.0, 5), 0, -15, (.2, .8)); k.put(_flame(k, 3.0, .5, 2500), 0, -10); k.shape((0, 0), (.4, 1), (2.5, 1), (3.0, 0)); k.room(.8, -18); return .4

def _tick(k, t, db, speed=1.0): k.put(k.hit("crack", 1, .035, 2.4 * speed, 1500), t, db); k.put(k.metal(3, 2.6 * speed, .06), t, db - 8)
def time_stop(k):
    for i, t in enumerate((0, .22, .48, .84)): _tick(k, t, -5, 1 - .16 * i)
    k.put(rise(k.air(.6, 4000, 260, .9, .9)), .55, -8); k.boom(1.18, 250, 30, 1.3, 3.4, 0); k.put(fall(_slow(k.metal(9, .35, 2.4), .6)[: int(2.4 * SR)]), 1.18, -7); k.put(k.hit("blast", 0, 1.6, .5, 30, 500), 1.18, -6); k.room(2.6, -11); return 1.18
def time_resume(k):
    x = k.metal(9, .5, 1.0)[::-1]; k.put(rise(x, 1.5), 0, -5); k.put(rise(k.air(1.0, 180, 5200, .9, .96)), 0, -3, (.2, .8)); k.boom(1.0, 190, 60, .2, 2, -2); k.snap(1.0, -8)
    for i in range(3): _tick(k, 1.18 + .22 * i, -9)
    k.room(.9, -16); return 1.0
def time_rewind(k):
    t = 0.0
    for i in range(11): x = [k.hit("crack", None, .22, 1.2), k.metal(int(k.rng.integers(1, 11)), 1.2, .25), k.hit("rock", None, .22, 1.1)][i % 3]; k.put(rise(x[::-1], 1.6), t, -5, .2 + .06 * i); t += .15 - .008 * i
    k.put(k.air(1.4, 500, 3300, 1, .85, k.tex("wind", 1.4, 1.5)[::-1]), 0, -7, (.9, .1)); k.put(k.hit("blast", 0, .5, .9, 60, 3000)[::-1], t - .3, -4); k.room(.7, -18); return t + .2
def time_slow(k):
    n = int(2.6 * SR); src = k.tex("wind", 2.6, 1.0); ph = np.cumsum(1.25 - 1.05 * np.linspace(0, 1, n) ** .6); y = np.interp(ph / ph[-1] * (n - 1) * .62, np.arange(n), src); k.put(k.tone(y, 40, 1400), 0, -3)
    for i in range(5): x = _slow(k.hit("crack", 1, .05, 1.8), 1 / (1 + .45 * i)); k.put(x, .18 * i + .075 * i * i, -6)
    k.boom(.05, 130, 28, 1.6, 2.4, -2); k.shape((0, 1), (2.0, .8), (2.7, 0)); k.room(2.0, -12); return .05

def drama_menace(k):
    for i in range(6): t = .52 * i; k.boom(t, 105, 41, .32, 3.5, -3 + .5 * i); k.put(k.hit("rock", 10, .3, .4, 40, 420), t, -4 + .5 * i); k.put(fall(k.buzz(.34, 46, 43, 4, 520)), t, -9 + .6 * i)
    k.room(1.4, -13, 60); return .002
def drama_heart(k):
    for i in range(4): t = .86 * i; k.boom(t, 82, 44, .17, 2.4, 0); k.boom(t + .27, 70, 40, .13, 2.0, -5)
    k.put(k.tex("wind", 3.5, .4, hi=150), 0, -14); k.shape((0, 1), (3.0, 1), (3.5, 0)); k.room(.5, -20, 40); return .002
def drama_reveal(k):
    k.put(rise(k.hit("blast", 0, 1.4, .8, 40)[::-1], 1.2), 0, -4); k.put(rise(k.metal(9, .5, 1.3)[::-1]), .1, -9); t = 1.42; k.boom(t, 160, 33, 1.3, 3.2, 1); k.put(k.hit("storm", 4, 3.0, .6, 35, 1800), t, -3); k.put(k.metal(9, .3, 2.6), t, -9); k.room(2.8, -12); return t
def drama_dread(k):
    k.put(k.tex("wind", 4.2, .33, hi=420), 0, 0, (.2, .8)); k.put(k.buzz(4.2, 41, 38, 3, 260), 0, -5)
    for t in (.9, 2.0, 2.9): k.put(rise(k.metal(9, .27, 1.3)[::-1], 1.2), t - .4, -14, k.rng.random())
    k.shape((0, 0), (2.8, 1), (4.2, 0)); k.room(2.8, -9, 60); return 2.8

def blast_small(k):  k.snap(0, -4); k.boom(0, 210, 48, .4, 3, -1); k.put(k.hit("blast", 0, 1.1, 1.25), 0, 0); k.put(k.hit("rock", 9, .8), .08, -11); k.room(.8, -18); return .002
def blast_implode(k):
    k.put(rise(k.hit("blast", 0, 1.0, .9)[::-1], 1.4), 0, -2); k.put(rise(k.air(1.0, 3600, 160, .8, .96, k.tex("wind", 1.0, 1.2))), 0, 0, (.9, .5)); k.shape((0, 1), (.985, 1), (1.0, 0)); k.boom(1.22, 230, 28, 1.6, 4, 2); k.put(k.hit("blast", 0, 2.2, .6, 28), 1.22, 0); k.snap(1.22, -5); return 1.22

def cut_swipe(k):  k.put(k.air(.24, 500, 3800, .9, .6), 0, 0, (.05, .95)); k.put(k.hit("crack", 6, .05, 1.6, 700), .15, -12); k.room(.3, -22); return .15
def cut_slam(k):  k.put(k.air(.20, 300, 2400, peak=.92), 0, -7); k.boom(.19, 200, 40, .7, 3.4, 1); k.put(k.hit("rock", 10, .3, .6, 60, 2500), .19, -2); k.put(k.hit("crack", 9, .2, .8), .19, -4); k.room(1.4, -14); return .19
def cut_riser(k):
    k.put(rise(k.air(2.4, 160, 3800, .75, .97, k.tex("wind", 2.4, 1.1)), .8), 0, 0, (.3, .7)); k.put(rise(k.buzz(2.4, 48, 92, 4, 900), 1.7), 0, -6); t = 0.0
    while t < 2.35: q = t / 2.4; k.put(k.hit("rock", 10, .12, .6, 60, 800), t, -15 + 11 * q); t += .30 - .23 * q
    k.shape((0, 1), (2.38, 1), (2.4, 0)); return 2.4

def dark_portal(k):
    k.put(swell(k.tex("wind", 3.0, .42, hi=900)), 0, 0, (.1, .9)); k.put(swell(k.tex("fire", 3.0, .35, hi=1600)[::-1]), 0, -4, (.9, .1)); k.put(swell(k.buzz(3.0, 44, 66, 4, 500)), 0, -4); k.boom(1.3, 140, 30, 1.2, 3, -3)
    for i in range(5): k.put(rise(k.metal(9, .3 + .05 * i, .6)[::-1]), .4 + .33 * i, -16, k.rng.random())
    k.room(2.4, -11, 80); return 1.3
def dark_curse(k):
    for i in range(16): t = .13 * i + k.rng.uniform(0, .05); k.put(rise(k.air(.2, 700, 1900 + 60 * i, 1.4, .8, k.tex("wind", .2, 1.8))), t, -8 + .4 * i, k.rng.random())
    k.put(rise(k.buzz(2.3, 52, 39, 6, 700)), 0, -3); k.put(k.hit("crack", 5, .3, .5, 60, 2200), 2.3, -2); k.boom(2.3, 120, 32, .9, 3, -1); k.room(1.8, -11); return 2.3


FAMILIES = ("swing", "draw", "step", "punch", "fire", "bolt", "ice", "earth", "wind", "power", "time", "drama", "blast", "cut", "dark")
PACK: Dict[str, Callable[[Kit], float]] = {n: f for fam in FAMILIES for n, f in list(globals().items()) if n.startswith(fam + "_") and callable(f)}


def register(names: Dict[str, Any], families: Tuple[str, ...]) -> None:
    PACK.update({n: f for fam in families for n, f in names.items() if n.startswith(fam + "_") and callable(f)})


def raw(assets_dir: Path, duration: float = 0, intensity: float = .8, asset: str = "water/splash_04", pitch: float = 0.0, seed: int = 1,
        **_: Any) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Any of the 635 recordings as it is: params {"asset": "beast1/roar_02", "pitch": -4}. "water/splash_*" picks one."""
    x = Kit(assets_dir, seed).f(asset, 2 ** (pitch / 12), None) * _db(-3 + 12 * (intensity - .8))
    return np.stack([x, x], axis=1), .001, {"source_type": "cc0_organic", "asset": f"oga/{asset}", "license": "CC0 1.0"}


def render(assets_dir: Path, name: str, seed: int = 1, pitch: float = 0.0, intensity: float = .8, **_: Any) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    k = Kit(assets_dir, seed)
    hit = PACK[name](k)
    y = k.y
    e = np.abs(y).max(axis=0)
    y = y[:, : int(np.nonzero(e > e.max() * .0025)[0][-1]) + 1]
    if pitch:
        sp = 2 ** (pitch / 12)
        y = np.stack([_slow(c, sp) for c in y])
        hit /= sp
    w = int(.3 * SR)
    p = np.cumsum(np.pad((y ** 2).mean(axis=0), (1, w)))
    r = np.sqrt(np.max(p[w:] - p[:-w]) / w + 1e-12)
    y = np.tanh(y * (_db(-14) / r))  # same loudness for the busiest 0.3 s of every sound
    f = min(int(.05 * SR), y.shape[1] // 4)
    y[:, -f:] *= np.linspace(1, 0, f)
    y *= min(_db(-1.5) / np.abs(y).max(), 1) * _db(12 * (intensity - .8))
    return y.T, hit, {"source_type": "hybrid", "asset": "assets/organic (see SOURCES.md)", "license": "CC0 / Public Domain + procedural"}


from engine import pack_real  # noqa: E402,F401  (adds its families to PACK)

GENERATORS = {**{n: partial(render, name=n) for n in PACK}, "raw": raw}
