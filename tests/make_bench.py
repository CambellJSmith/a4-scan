"""Render the ground-truth datasets used by tests/bench.py into bench_out/data."""
import dataclasses
import sys
from pathlib import Path

from a4scan.synth import Phone, render_dataset, scenes

ROOT = Path(__file__).resolve().parents[1] / "bench_out" / "data"


PHONE12 = Phone(width=4000, height=3000, f_rel=0.74, k=(0.09, -0.19, 0.08, -0.0005, 0.0006), breathing=0.004, ois_px=10.0,
                noise=0.014, sharpen=0.8, psf=0.95, jpeg=88)


def datasets():
    s = scenes()
    r = dataclasses.replace
    plain_table = (0.10, 0.10, 0.11, 0.02, 14.0)
    return {
        "block": dict(scene=s["block"], seed=1),
        "can": dict(scene=s["can"], seed=2),
        "bracket": dict(scene=s["bracket"], seed=3),
        "small": dict(scene=s["small"], seed=4, dist=360.0),
        "ball": dict(scene=s["ball"], seed=5),
        "faint": dict(scene=s["faint"], seed=6),
        # plain object on a plain table, with and without the printed sheet
        "faint_plain_table": dict(scene=r(s["faint"], table=plain_table), seed=7),
        "faint_printed": dict(scene=r(s["faint"], table=plain_table, pattern=True), seed=8),
        # sheet not the nominal size, corners curling up, glossy paint
        "offsize_sheet": dict(scene=r(s["block"], sheet=(298.1, 210.7)), seed=9),
        "curled_sheet": dict(scene=r(s["block"], lift=(2.5, 0.0, 1.5, 3.0)), seed=10),
        "glossy": dict(scene=r(s["block"], gloss=0.35), seed=11),
        # circuit boards, and a printed card that must not be taken for one with holes
        "pcb": dict(scene=s["pcb"], seed=13, dist=400.0),
        "pcb_black": dict(scene=s["pcb_black"], seed=14, dist=380.0),
        "pcb_parts": dict(scene=s["pcb_parts"], seed=15, dist=400.0),
        "pcb_notch": dict(scene=s["pcb_notch"], seed=18, dist=400.0),
        # rendered after everything was settled, and with yet another phone
        "pcb_fresh": dict(scene=s["pcb_fresh"], seed=41, dist=370.0,
                          ph=Phone(f_rel=0.81, k=(-0.05, 0.11, -0.06, 0.0004, -0.0003), psf=0.75, sharpen=0.3)),
        "pcb_fresh2": dict(scene=s["pcb_fresh2"], seed=57, dist=390.0,
                           ph=Phone(width=4000, height=2250, f_rel=0.76, k=(0.02, -0.04, 0.02, 0.0003, 0.0002), psf=0.8, sharpen=0.7,
                                    noise=0.011, jpeg=90)),
        "pcb_fresh3": dict(scene=s["pcb_fresh3"], seed=83, dist=420.0),
        "card": dict(scene=s["card"], seed=16, dist=400.0),
        "pcb_12mp": dict(scene=s["pcb"], seed=17, dist=400.0, ph=PHONE12),
        # full 12-megapixel stills from a softer, noisier phone with another lens
        "bracket_12mp": dict(scene=s["bracket"], seed=12, ph=PHONE12),
    }


if __name__ == "__main__":
    want = sys.argv[1:] or list(datasets())
    for name in want:
        if (ROOT / name / "truth.json").exists():
            print(name, "already rendered")
            continue
        render_dataset(out=ROOT / name, n=40, **{"ph": Phone(), **datasets()[name]})
