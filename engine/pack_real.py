"""The big pack, part 2: built from the OpenGameArt CC0 recordings (assets/organic/oga)."""

from typing import Dict

import numpy as np

from engine.dsp import SR
from engine.pack import fall, register, rise, swell
from engine.swords import _slow


def _many(k, name, n, span, db, sp=(.8, 1.2), p=1.0, lo=60, hi=None, drop=0.0, at=0.0):
    """n takes scattered over `span` seconds."""
    for _ in range(n):
        t = span * k.rng.random() ** p
        k.put(k.f(name, k.rng.uniform(*sp), lo, hi), at + t, db - drop * t + k.rng.uniform(-5, 0), k.rng.uniform(.08, .92))


def _steps(k, names, times, db=0, sp=(.93, 1.07), lo=50, hi=None):
    for i, t in enumerate(times):
        k.put(k.f(names[i % len(names)], k.rng.uniform(*sp), lo, hi), t + k.rng.uniform(-.008, .008), db + k.rng.uniform(-2, 0), .42 if i % 2 else .58)


def water_big(k):
    k.put(k.f("water/splash_04", .75, 30), 0, 0); k.put(k.f("water/splash_01", .8), .01, -3, .3); k.put(k.f("water/splash_05", .7), .03, -4, .7); k.boom(0, 130, 40, .4, 2.2, -4); _many(k, "water/splash_*", 7, .9, -12, (.9, 1.3), 1, drop=8, at=.25); k.room(1.0, -17); return .003
def water_small(k):  k.put(k.f("water/splash_09"), 0, 0); k.put(k.f("water/splash_02", 1.1), .01, -5, .6); k.put(k.f("water/splash_15", 1.2), .12, -12, .35); k.room(.6, -18); return .003
def water_wave(k):
    k.put(swell(k.loop("water/loop_water_03", 2.6, .5)), 0, -3, (.1, .9)); k.put(k.air(2.4, 180, 1500, .7, .62), 0, -5, (.1, .9)); k.put(k.f("water/splash_07", .6), 1.45, 0, .7); k.put(k.f("water/splash_04", .6, 30), 1.45, -2, .6); k.boom(1.45, 110, 38, .5, 2, -5); k.room(1.2, -16); return 1.45
def water_under(k):
    k.put(k.f("water/splash_04", .7, 30, 1500), 0, 0); k.put(k.loop("water/loop_bubbles_02", 3.0, .6, 40, 900), .1, -3, (.3, .7)); k.put(k.tex("wind", 3.0, .4, hi=260), .1, -8); k.boom(0, 100, 36, .8, 2, -3); k.shape((0, 1), (2.0, .7), (3.1, 0)); k.room(1.8, -11, 60); return .003

def glass_break(k):  k.put(k.f("break/glass_breaking_01"), 0, 0); k.put(k.f("break/glass_breaking_03", .85), .004, -4, .3); k.put(k.f("break/glass_falling_02"), .28, -7, .7); k.room(.6, -18); return .002
def glass_window(k):
    k.put(k.f("break/hit_02", .9), 0, -3); k.snap(0, -8); k.put(k.f("break/glass_breaking_01", .7), 0, 0, .4); k.put(k.f("break/glass_breaking_04", .8), .02, -1, .65); k.put(k.f("break/glass_breaking_06", .75), .05, -3, .3); _many(k, "break/glass_falling_*", 11, 1.3, -7, (.75, 1.15), 1.2, 300, drop=6, at=.15); k.room(1.1, -15); return .002
def glass_crack(k):
    for t, n, s, d in ((0, "break/glass_hit_01", .8, -3), (.42, "break/glass_hit_02", .7, -6), (.61, "misc2/glass_04", .8, -6), (.92, "break/glass_hit_01", 1.1, -5)): k.put(k.f(n, s), t, d, k.rng.uniform(.3, .7)); k.put(k.hit("crack", None, .14, 1.9, 1200), t + .01, d - 4)
    k.put(k.f("break/glass_breaking_05", .9), 1.18, 0); k.room(.9, -14, 600); return 1.18
def glass_rain(k):
    _many(k, "break/glass_falling_*", 20, 2.0, -4, (.8, 1.4), .9, 400, drop=4); _many(k, "misc1/glass_0*", 6, 1.8, -10, (1.1, 1.6), 1, 600, drop=3); k.room(1.6, -12, 700); return .05

def foot_snow(k):  _steps(k, [f"snow/gravel_{i:02d}" for i in (1, 4, 7, 10, 13, 16)], [.52 * i for i in range(6)]); k.room(.3, -24); return .01
def foot_run(k):
    _steps(k, [f"snow/gravel_and_ice_{i:02d}" for i in range(1, 11)], [.27 * i for i in range(10)], 0, (.95, 1.15)); [k.boom(.27 * i, 120, 60, .05, 1.2, -13) for i in range(10)]; k.room(.3, -23); return .01
def foot_wood(k):  _steps(k, [f"misc2/footstep_wood_{i:02d}" for i in (1, 2, 3, 4)], [.55 * i for i in range(5)], 0, (.85, 1)); k.put(k.f("misc1/door_01", 1.0, sec=.7), 1.3, -17); k.room(1.1, -12); return .01

def _horse(k, sec, speed, db=0, pan=.5, lo=70, at=0.0, start=2.6): x = k.f("horse/Trot", speed, lo, trim=False); i = int(start / speed * SR); k.put(x[i:i + int(sec * SR)], at, db, pan)
def horse_trot(k):  _horse(k, 3.4, 1.0); k.shape((0, 1), (3.0, 1), (3.4, 0)); k.room(.5, -20); return .1

def beast_growl(k):
    k.put(k.f("beast1/monster_04", .7, 30, trim=False), 0, 0, .45); k.put(k.f("beast1/monster_07", .65, 30, trim=False), .5, -2, .6); k.put(k.f("beast2/monster_20", .7, 30, trim=False), 1.1, -1, .5); k.room(.9, -17, 100); return .8
def beast_giant(k):
    for i in range(4): t = .95 * i; k.boom(t, 120, 33, .5, 2.8, 0); k.put(k.f("beast2/stomp_01", .5, 30), t, 0); k.put(k.f("break/rock_falling_0*", .6), t + .06, -11, k.rng.random()); k.put(k.hit("rock", 10, .4, .45, 40, 900), t, -5)
    k.put(k.f("beast1/monster_07", .5, 30, 900, trim=False), 1.5, -9); k.room(1.6, -13, 60); return .003

def _fist(k, t, n, sp=1.0, db=0, w=.4, pan=.5): k.put(k.f(f"punch/hit{n:02d}", sp, 40), t, db, pan); k.boom(t, 160 + 50 * w, 62 - 18 * w, .08 + .22 * w, 1.6 + 1.6 * w, db - 9 + 6 * w)
def fist_body(k):  _fist(k, 0, 5, .85, 0, .3); k.put(k.f("misc1/slam_02", 1.0, 40, 900), 0, -7); k.room(.35, -20); return .002
def fist_face(k):  k.put(k.air(.12, 600, 2600, peak=.85), 0, -13); _fist(k, .11, 12, 1.0, 0, .2); k.put(k.hit("crack", 5, .09, 1.1, 500, 5000), .111, -9); k.room(.35, -20); return .11
def fist_kick(k):
    k.put(k.air(.32, 160, 1100, peak=.88), 0, -7, (.8, .5)); _fist(k, .30, 20, .68, 0, 1); _fist(k, .302, 9, .8, -4, .2); k.put(k.f("break/hit_07", .7, 35), .30, -3); k.put(k.air(.6, 900, 180, .8, .15), .31, -11, (.5, .1)); k.room(.8, -16); return .30
def fist_combo(k):
    ts = (0, .19, .35, .47, .78)
    for i, t in enumerate(ts): last = i == 4; k.put(k.air(.13, 500, 2300, peak=.85), t - .11, -13, .3 + .1 * i); _fist(k, t, (3, 8, 14, 17, 20)[i], .72 if last else k.rng.uniform(.9, 1.1), 0 if last else -5 + i, 1 if last else .15, (.35, .65, .4, .6, .5)[i])
    k.put(k.f("break/hit_02", .75, 35), .78, -2); k.room(.6, -18); return .78

def wood_break(k):  k.put(k.f("break/wood_breaking_01", .75), 0, 0, .4); k.put(k.f("break/wood_breaking_04", .7), .01, -1, .6); k.put(k.f("break/wood_hit_02", .8, 40), 0, -2); k.put(k.f("break/wood_falling_01"), .3, -8, .7); k.room(.5, -19); return .003
def wood_gate(k):
    k.put(k.f("misc1/door_01", .5, 50, trim=False), 0, -2, (.3, .6)); k.put(k.f("misc1/door_02", .42, 40, trim=False), .5, -4, (.7, .4)); k.put(k.f("misc1/slam_02", .55, 30), 5.2, 0); k.put(k.f("rpg/chain_03", .7), 4.9, -11); k.boom(5.2, 105, 38, .5, 2.2, -3); k.room(2.0, -11); return 5.2
def wood_crash(k):
    k.boom(0, 170, 45, .3, 2.6, -1); k.put(k.hit("crack", 9, .35, .7, 90), 0, -2)
    for i, n in enumerate((1, 2, 3, 4)): k.put(k.f(f"break/wood_breaking_{n:02d}", .6 + .1 * i), .015 * i, -2, .2 + .2 * i)
    _many(k, "break/wood_falling_*", 6, 1.1, -5, (.7, 1.2), 1.2, drop=5, at=.15); _many(k, "break/wood_hit_*", 6, 1.2, -9, (.9, 1.5), 1.2, drop=5, at=.2); k.room(.8, -17); return .003

def chain_rattle(k):
    for i in range(7): k.put(k.f("rpg/chain_0*", k.rng.uniform(.8, 1.05)), .24 * i + k.rng.uniform(0, .05), -4 + k.rng.uniform(-4, 0), k.rng.uniform(.3, .7))
    k.room(1.0, -14); return .05
def chain_break(k):
    k.put(rise(k.f("rpg/chain_02", .7)[::-1]), 0, -6); t = .72; k.put(k.metal(3, .8, .6), t, -2); k.put(k.f("break/metal_hit_01", .7), t, -1); k.snap(t, -5); k.boom(t, 180, 62, .15, 2, -5); _many(k, "rpg/chain_0*", 5, .7, -5, (.8, 1.2), 1, drop=6, at=t + .12); k.room(1.1, -14); return t
def chain_throw(k):
    k.put(k.air(.5, 250, 1800, peak=.8), 0, -5, (.1, .9))
    for i in range(6): k.put(k.f("rpg/chain_0*", 1.25 + .06 * i, sec=.2), .07 * i, -8 + i, .1 + .15 * i)
    k.put(k.f("break/metal_hit_02", .8), .5, 0, .85); k.put(k.f("rpg/chain_03", .9), .53, -5, .85); k.room(.9, -15); return .5

def armor_walk(k):
    for i in range(5): t = .6 * i; k.put(k.f("misc2/footstep_wood_02", .7, 40), t, -2, .45 + .1 * (i % 2)); k.put(k.f(("rpg/metal_01", "misc2/metal_05", "rpg/metal_03", "misc2/metal_02")[i % 4], .85), t - .02, -5, .4 + .2 * (i % 2)); k.put(k.f("rpg/chain_01", .9), t + .06, -14)
    k.room(.9, -15); return .6
def armor_fall(k):
    k.boom(0, 130, 48, .2, 2, -3); k.put(k.f("break/hit_07", .8, 35), 0, -1); k.put(k.f("break/metal_falling_01", .7), 0, 0, .4); k.put(k.f("break/metal_falling_02", .75), .08, -2, .65); _many(k, "break/metal_falling_*", 4, .9, -8, (.8, 1.1), 1, drop=4, at=.25); k.put(k.f("rpg/chain_03", .9), .1, -8); k.room(.9, -15); return .003
def armor_shield(k):  k.put(k.metal(3, .62, .9), 0, -3); k.put(k.f("misc2/metal_hit_01", .75), 0, 0); k.put(k.f("misc1/slam_04", .8, 40), 0, -3); k.boom(0, 160, 58, .18, 2.2, -4); k.room(.9, -15); return .002

def slime_splat(k):  k.put(k.f("water/slime_10", .8, 35), 0, 0); k.put(k.f("water/slime_03", .8), 0, -2, .4); k.put(k.f("water/slime_08", .9), .02, -4, .65); k.boom(0, 130, 55, .1, 1.6, -6); k.room(.5, -19); return .003
def slime_crawl(k):
    for i in range(9): k.put(k.f("water/slime_*", k.rng.uniform(.55, .85), 60, 5000), .26 * i + k.rng.uniform(0, .06), -5 + k.rng.uniform(-4, 0), .15 + .08 * i)
    k.room(.6, -18); return .05
def slime_swallow(k):  k.put(k.f("water/slime_15", .6, 40, 2500, trim=False), 0, -2); k.put(k.f("water/bubble_02", .6, 40, trim=False), .55, 0); k.put(k.f("water/slime_16", .6, 40, 2000), 1.05, -3); k.boom(1.05, 95, 48, .12, 1.4, -6); k.room(.5, -18); return 1.05


def gong_reverse(k):
    x = k.f("misc1/gong_02", .5, 30)[::-1]; y = k.f("misc1/gong_01", .5, 60)[::-1]; e = max(len(x), len(y)) / SR; k.put(rise(x, 1.2), e - len(x) / SR, 0); k.put(rise(y, 1.2), e - len(y) / SR, -4); k.put(rise(k.air(e, 200, 3000, .8, .97)), 0, -10); return e

def army_march(k):
    for i in range(7):
        for _ in range(9): t = .55 * i + abs(k.rng.normal(0, .028)); p = k.rng.uniform(.05, .95); k.put(k.f("snow/gravel_*", .8), t, -8 + k.rng.uniform(-4, 0), p); k.put(k.f("misc2/footstep_wood_0*", .65, 40, 900), t, -7 + k.rng.uniform(-4, 0), p)
        k.put(k.f("rpg/chain_0*", .9), .55 * i + .05, -17, k.rng.random()); k.put(k.f("misc2/metal_0*", .9), .55 * i + .02, -17, k.rng.random()); k.boom(.55 * i, 105, 46, .13, 1.8, -6)
    k.room(1.5, -13); return .01
def army_clash(k):
    for _ in range(26): t = 3.2 * k.rng.random(); d = k.rng.uniform(-17, -5); p = k.rng.random(); k.put(k.metal(int(k.rng.integers(1, 11)), k.rng.uniform(.65, .95), .9), t, d, p); k.put(k.metal(int(k.rng.integers(1, 11)), k.rng.uniform(.45, .6), .7), t, d - 3, p)
    _many(k, "punch/hit*", 12, 3.2, -10, (.7, 1)); _many(k, "misc2/metal_0*", 12, 3.2, -13); _many(k, "snow/gravel_*", 40, 3.3, -13, (.7, 1)); k.put(k.tex("rock", 3.4, .45, hi=500), 0, -10); k.shape((0, .5), (.8, 1), (2.8, 1), (3.6, 0)); k.room(1.6, -13); return .8

def rain_steady(k):  k.put(k.loop("water/loop_rain", 5), 0, 0, .3); k.put(k.loop("water/loop_rain", 5, .9), 0, -1, .7); k.shape((0, 0), (.4, 1), (4.4, 1), (5, 0)); return .4
def rain_storm(k):
    k.put(k.loop("water/loop_rain", 6, .85), 0, -3, .25); k.put(k.loop("water/loop_rain", 6, 1.05), 0, -3, .75); k.put(k.tex("wind", 6, .7, hi=1200), 0, -9, (.2, .8)); k.put(k.hit("storm", 4, 3.4, .8, 30), 1.6, 2); k.put(k.hit("storm", 1, 2.0, .6, 30, 700), 3.6, -3, .7); k.shape((0, 0), (.4, 1), (5.2, 1), (6, 0)); return 1.6
def rain_inside(k):  k.put(k.loop("water/loop_rain", 5, .7, 60, 850), 0, 0, .4); k.put(k.hit("storm", 5, 3.5, .6, 30, 300), 1.2, -3, .7); [k.put(k.f("water/bubble_02", 1.6, 200), t, -12, .75) for t in (.5, 1.35, 2.2, 3.05, 3.9)]; k.shape((0, 0), (.5, 1), (4.3, 1), (5, 0)); k.room(.8, -14, 80); return .5
def rain_freeze(k):
    k.put(k.loop("water/loop_rain", 1.6), 0, 0, .3); k.put(k.loop("water/loop_rain", 1.6, .9), 0, -1, .7); k.shape((0, 0), (.3, 1), (1.5, 1), (1.505, 0), (9, 0)); y = k.y.copy(); k.y[:] = 0
    k.boom(1.5, 210, 30, 1.0, 3, 0); k.put(k.metal(9, .33, 1.8), 1.5, -9); [k.put(k.f("water/bubble_02", 1.7, 300), t, -8, p) for t, p in ((2.5, .3), (3.1, .7), (3.5, .45))]; k.room(2.6, -10, 100); k.y += y; return 1.5

def loot_coins(k):  k.put(k.f("rpg/item_coins_04"), 0, 0); k.put(k.f("rpg/item_coins_01", .9), .1, -4, .35); k.put(k.f("rpg/item_coins_03", 1.1), .45, -6, .65); k.room(.4, -21); return .003
def loot_lock(k):  k.put(k.f("rpg/lock_02"), 0, -3); k.put(k.f("rpg/lock_03", .8), .35, 0); k.put(k.f("misc1/metal_03", .9), .36, -6); k.put(k.f("misc1/door_open", .8), .75, -5); k.room(.8, -16); return .352
def loot_page(k):  k.put(k.f("rpg/book_0*", trim=False), 0, 0, (.7, .3)); k.put(k.f("misc1/paper_02", trim=False), .3, -4, (.3, .7)); k.room(.3, -23); return .1
def loot_chest(k):
    k.put(k.f("rpg/lock_02", .8), 0, -4); k.put(k.f("misc1/door_01", .9, trim=False, sec=1.3), .3, -5); k.put(k.f("misc1/wooded_box_open", .7), 1.1, -1); k.put(k.f("rpg/item_coins_04"), 1.35, -5); [k.put(k.f("rpg/item_gem_0*", 1 + .1 * i, 500), 1.35 + .09 * i, -13, k.rng.random()) for i in range(7)]; k.room(1.5, -12); return 1.1

def mech_start(k):
    k.put(k.f("misc1/metal_08", .7, 30), 0, -2); k.put(rise(k.loop("misc2/loop_machine_04", 2.2, .6), 1), .15, -3); k.put(rise(k.loop("misc2/loop_machine_01", 2.2, .8), 1), .15, -4); k.put(rise(k.buzz(2.2, 40, 95, 4, 1400), .8), .15, -5); k.put(k.f("misc1/metal_09", .6, 30), 2.35, 0); k.boom(2.35, 140, 42, .4, 2.6, -2); k.room(1.2, -14); return 2.35
def mech_walk(k):
    for i in range(4): t = .85 * i; k.put(k.f("misc2/loop_machine_04", 1.1, 80, sec=.32, trim=False), t + .02, -12); k.put(k.f("misc1/metal_08", .55, 30), t + .4, -1, .42 + .16 * (i % 2)); k.put(k.f("misc1/slam_02", .55, 30), t + .4, -1); k.boom(t + .4, 120, 36, .35, 2.6, -1); k.put(k.f("misc2/metal_0*", .7), t + .46, -13, k.rng.random())
    k.room(1.2, -14, 80); return .403


# --- second round: rebuilt from the material that passed the first listening test ------------
_HOOF: Dict[int, np.ndarray] = {}
_HOOF_AT = (.488, .593, 1.105, 1.745, 1.927, 2.223, 2.551, 3.047, 3.381, 3.575, 3.868, 4.239, 4.757, 5.31, 5.944, 7.628, 7.826, 8.489, 8.677, 8.977, 9.849, 10.226, 11.095, 11.305, 12.129)


def _hoof(k, t, db, pan, speed=1.0, hi=None):
    """One real hoof beat cut out of the trot recording."""
    if not _HOOF:
        x = k.f("horse/Trot", 1, 55, trim=False)
        for i, a in enumerate(_HOOF_AT):
            y = x[int((a - .006) * SR): int((a + .16) * SR)].copy()
            y[:96] *= np.linspace(0, 1, 96)
            _HOOF[i] = y * np.linspace(1, 0, len(y)) ** 1.5 / (np.abs(y).max() + 1e-9)
    y = _slow(_HOOF[int(k.rng.integers(len(_HOOF)))], speed * k.rng.uniform(.94, 1.06))
    k.put(k.tone(y, None, hi), t, db, pan)
def horse_gallop(k):
    for i in range(8):
        for o, d, p in ((0, -6, .4), (.105, -4, .6), (.20, 0, .5)): t = .43 * i + o + k.rng.uniform(-.006, .006); _hoof(k, t, d, p, .92); k.boom(t, 115, 55, .06, 1.4, d - 11)
    k.room(.4, -22); return .20
def horse_charge(k):
    for _ in range(13):
        a, r, p, d = k.rng.uniform(0, .43), k.rng.uniform(.40, .46), k.rng.uniform(.04, .96), k.rng.uniform(-9, -2)
        for i in range(9):
            for o in (0, .105, .20): _hoof(k, a + r * i + o + k.rng.uniform(-.012, .012), d + (2 if o == .20 else -2), p, k.rng.uniform(.75, 1), 3500 if d < -6 else None)
    k.put(k.tex("rock", 4.3, .4, hi=160), 0, -7); k.shape((0, .1), (2.6, 1), (3.4, 1), (4.3, 0)); k.room(.9, -17); return 2.6
def horse_pass(k):
    for i in range(9):
        for o in (0, .105, .20): t = .42 * i + o; far = abs(t - 1.7) / 1.7; _hoof(k, t, -17 * far + (0 if o == .20 else -4), .03 + .94 / (1 + np.exp(-3.2 * (t - 1.7))), 1.0 if t < 1.7 else .9, 9000 * 2 ** (-3 * far))
    k.room(.6, -20); return 1.7


def _burn(k, sec, speed=1.0, lo=60, hi=None): return k.tex("fire", sec, speed, lo=lo, hi=hi) * 2
def fire_ignite(k):
    k.put(k.f("misc1/paper_02", 1.5, 900, sec=.12), 0, -14); k.put(k.air(.75, 150, 620, .7, .3, k.tex("wind", .75, .7)), .10, 0, (.35, .65)); k.boom(.24, 98, 44, .28, 1.5, -5); k.put(fall(k.air(.5, 2600, 700, .9, .25)), .2, -12); k.put(fall(_burn(k, 2.3, .9), 1.1), .22, -2, .4); k.put(fall(_burn(k, 2.3, .55, hi=1200)), .22, -4, .62); k.room(.7, -19); return .24
def fire_ball(k):
    k.put(k.air(.72, 260, 1500, .75, .8, k.tex("wind", .72, 1.1)), 0, -4, (.05, .55)); k.put(rise(_burn(k, .72, 1.2)), 0, -7, (.05, .55)); t = .72
    k.boom(t, 200, 44, .5, 2.8, 0); k.put(k.hit("blast", 0, 1.3, 1.05, 45), t, 0, .55); k.put(k.hit("storm", 4, 1.4, .9, 60, 2500), t, -7); k.put(fall(_burn(k, 1.9, .9)), t + .06, -6, (.6, .75)); k.room(1.0, -17); return t
def fire_jet(k):
    n = int(2.5 * SR); w = .72 + .28 * np.interp(np.arange(n), np.linspace(0, n, 30), k.rng.uniform(-1, 1, 30))
    k.put(k.tex("wind", 2.5, 1.9, lo=250, hi=3600) * w, .1, -2, .38); k.put(k.tex("wind", 2.5, .8, lo=60, hi=420) * w, .1, 0, .6); k.put(_burn(k, 2.5, 1.5, 300), .1, -2, (.3, .7)); k.put(k.air(.4, 160, 1300, .7, .5, k.tex("wind", .4)), 0, 1); k.boom(.12, 105, 48, .3, 1.6, -4)
    k.shape((0, 1), (.4, 1), (1.9, .85), (2.6, 0)); k.room(.8, -18); return .12

def ice_creep(k):
    t = 0.0
    while t < 1.8:
        q = t / 1.8; k.put(k.f(("break/glass_hit_01", "break/glass_hit_02", "misc2/glass_04")[int(k.rng.integers(3))], k.rng.uniform(1.3, 2.1), 900, sec=.09), t, -15 + 9 * q + k.rng.uniform(-5, 0), k.rng.uniform(.1, .9)); t += k.rng.uniform(.03, .12) * (1.4 - q)
    for i in range(6): k.put(k.f("snow/gravel_and_ice_*", 1.3, 500), .3 * i, -13 + 1.2 * i, k.rng.uniform(.2, .8))
    k.put(k.f("break/glass_breaking_05", .75, 150), 1.86, 0); k.boom(1.86, 170, 70, .1, 1.5, -9); k.room(1.4, -12, 900); return 1.86
def ice_shatter(k):
    k.boom(0, 190, 60, .2, 2, -4); k.put(k.f("snow/gravel_and_ice_05", .7, 120), 0, -4); k.put(k.f("break/glass_breaking_01", .62, 120), 0, 0, .4); k.put(k.f("break/glass_breaking_03", .8), .01, -3, .65); _many(k, "break/glass_falling_*", 9, 1.3, -8, (.9, 1.5), 1.1, 500, drop=6, at=.12); k.room(1.6, -12, 700); return .002
def ice_spikes(k):
    for i in range(5): t = .13 * i + .03; p = .12 + .18 * i; last = i == 4; k.put(k.air(.11, 1300, 5200, peak=.8), t - .03, -11, p); k.put(k.f("snow/gravel_and_ice_0*", 1.1, 150, sec=.2), t + .05, -7 + i, p); k.put(k.f("break/glass_breaking_05" if last else "break/glass_hit_0*", .7 if last else 1 - .07 * i, 200), t + .05, 0 if last else -6 + i, p); k.boom(t + .05, 190, 68, .1, 1.7, -10 + 1.5 * i)
    k.room(1.2, -13, 700); return .60

def spell_volley(k):
    for i, t in enumerate((.1, .34, .54, .80)): p = (.2, .75, .35, .6)[i]; g = -5 + 1.6 * i; k.put(k.air(.13, 1000, 6000 - 500 * i, 1.1, .75), t - .1, g - 2, p); k.put(fall(k.air(.45, 3200, 500, 1, .15, k.tex("wind", .45, 1.6))), t, g - 1, (p, 1 - p)); k.boom(t, 230, 62, .14 + .07 * i, 2.4, g); k.put(fall(k.arcs(.25, 30)), t, g - 10, p)
    k.room(1.2, -14); return .80

def bolt_chain(k):
    for i, t in enumerate((.1, .42, .62, 1.05)): g, p = -6 + 2 * i, (.15, .8, .35, .5)[i]; k.put(k.arcs(.2, 40), max(0, t - .12), g - 7, p); k.snap(t, g); k.put(k.hit("crack", 9 - i, .25, 1.1, 300), t, g - 3, p); k.put(k.hit("storm", (0, 5, 0, 4)[i], .5 + .9 * i, .95 - .05 * i, 40), t, g - 1, p); k.boom(t, 250, 45, .2 + .14 * i, 3, g - 4)
    k.put(fall(k.arcs(.9, 20)), 1.1, -11); k.room(1.6, -15); return 1.05
def punch_barrage(k):
    t = .1
    for i in range(16): _fist(k, t, int(k.rng.choice((3, 5, 8, 9, 12, 14, 17))), k.rng.uniform(.85, 1.12), -7 + .2 * i + k.rng.uniform(-1.5, 1), .12, k.rng.uniform(.3, .7)); t += .115 - .002 * i + k.rng.uniform(-.012, .012)
    t += .17; k.put(k.air(.24, 180, 1200, peak=.88), t - .22, -8); _fist(k, t, 20, .68, 1, 1); k.put(k.f("break/hit_02", .75, 35), t, -2); k.room(.7, -17); return t


FAMILIES = ("fire", "ice", "swing", "bolt", "punch", "water", "glass", "foot", "horse", "beast", "fist", "wood", "chain", "armor", "slime", "spell", "gong", "army", "rain", "loot", "mech")
register(globals(), FAMILIES)
