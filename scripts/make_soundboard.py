#!/usr/bin/env python3
"""Render every pack sound to output/soundboard/*.wav (parallel) and print measurements."""
import json, os, sys
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.dsp import SR, save_wav
from engine.library import GENERATORS
from engine.pack import PACK, render
OUT = ROOT / "output" / "soundboard"


def one(name):
    if name in PACK:
        y, hit, _ = render(ROOT / "assets/organic", name)
    else:
        kind, _, character = name.partition("@")
        y, hit, _ = GENERATORS[kind](ROOT / "assets/organic", **({"character": character} if character else {}))
    save_wav(OUT / f"{name}.wav", y)
    m = y.mean(1); e = np.convolve(np.abs(y).max(1), np.ones(48) / 48, "same")
    i = int(hit * SR); a, b = max(0, i - 2400), min(len(e), i + 2400)
    d = e[a + 96:b] - e[a:b - 96]
    s = np.abs(np.fft.rfft(m)) ** 2; f = np.fft.rfftfreq(len(m), 1 / SR)
    band = [float(10 * np.log10(s[(f >= lo) & (f < hi)].sum() / s.sum() + 1e-9)) for lo, hi in ((20, 120), (120, 600), (600, 3000), (3000, 16000))]
    return dict(name=name, sec=round(len(y) / SR, 2), hit=round(hit, 3), onset_err_ms=round((a + 48 + int(np.argmax(d)) - i) / 48), peak=round(float(np.abs(y).max()), 2), bands=[round(x) for x in band])


if __name__ == "__main__":
    only = tuple(sys.argv[1:])  # family names; nothing = everything
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as p:
        swords = [f"{k}@{c}" for k in ("real_sword_duel", "real_sword_clash", "sword_lock") for c in ("thin", "heavy", "grinding", "anime")
                  if (k, c) not in (("sword_lock", "heavy"), ("sword_lock", "grinding"))]
        rest = [n for n in GENERATORS if n not in PACK and "sword" not in n and n != "raw"]
        names = [n for n in (*PACK, *swords, *rest) if not only or n.split("_")[0] in only]
        old = {r["name"]: r for r in json.loads((OUT / "report.json").read_text())} if only else {}
        rep = list(p.map(one, names))
        old.update({r["name"]: r for r in rep})
    (OUT / "report.json").write_text(json.dumps(list(old.values()), indent=1))
    for r in rep:
        print(f"{r['name']:16}{r['sec']:6}s hit {r['hit']:<6} err {r['onset_err_ms']:4}ms peak {r['peak']} bands {r['bands']}")
