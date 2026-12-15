"""Tune core-SGM parameters on a tuning split; write the best to results/sgm_params.json.

Search is coarse-to-fine so it finishes in a few minutes:
  stage 1  cost:        window x mean_window          (P1, P2 at defaults)
  stage 2  smoothness:  P1 x P2 x adaptive_p2         (best cost from stage 1)
  stage 3  re-check window with the best P1/P2
Objective: mean bad-1.0 (non-occluded) over the tuning scenes.

Run: .venv/bin/python scripts/tune_sgm.py
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from stereo import datasets, sgm
from stereo.metrics import evaluate, region_masks

# split by scene so variants (E = exposure, L = lighting, P = perfect rectification) stay together
TUNE = ["Adirondack", "Jadeplant", "Motorcycle", "MotorcycleE", "Pipes", "Playtable", "PlaytableP", "Shelves"]
TEST = ["ArtL", "Piano", "PianoL", "Playroom", "Recycle", "Teddy", "Vintage", "teddy2003", "cones2003"]
METRIC = "bad1"

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    pairs = [datasets.load(n) for n in TUNE]
    masks = [region_masks(p) for p in pairs]
    gray = [sgm.to_gray(p["left"]) for p in pairs]
    cost_cache = {}
    log = []

    def score(params):
        key = (params["window"], params["mean_window"])
        if key not in cost_cache:
            cost_cache.clear()  # keep memory bounded: one cost-volume set at a time
            cost_cache[key] = [sgm.sad_cost_volume(p["left"], p["right"], p["ndisp"], *key) for p in pairs]
        vals = []
        for p, m, g, C in zip(pairs, masks, gray, cost_cache[key]):
            S = sgm.aggregate(C, params["P1"], params["P2"], 8, g, params["adaptive_p2"])
            d = sgm.select_disparity(S, True)
            vals.append(evaluate(d, p, masks=m)["nonocc"][METRIC])
        s = float(np.mean(vals))
        log.append({**params, METRIC: round(s, 3)})
        print(f"  {params}  ->  {METRIC} = {s:.2f}%", flush=True)
        return s

    best = dict(window=5, mean_window=0, P1=4.0, P2=64.0, adaptive_p2=False)

    print("stage 1: matching cost window / mean removal")
    grid = list(itertools.product([1, 3, 5, 7, 9], [0, 9, 15]))
    best_s, (w, mw) = min((score({**best, "window": w, "mean_window": mw}), (w, mw)) for w, mw in grid)
    best.update(window=w, mean_window=mw)

    print("stage 2: P1 / P2 / adaptive P2")
    grid = list(itertools.product([1.0, 2.0, 4.0, 8.0], [16.0, 32.0, 64.0, 128.0], [False, True]))
    res = [(score({**best, "P1": a, "P2": b, "adaptive_p2": c}), (a, b, c)) for a, b, c in grid if b > a]
    best_s, (a, b, c) = min(res)
    best.update(P1=a, P2=b, adaptive_p2=c)

    print("stage 3: re-check window")
    res = [(score({**best, "window": w}), w) for w in [3, 5, 7, 9]]
    best_s, w = min(res)
    best["window"] = w

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "tuning.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(log[0]))
        wr.writeheader()
        wr.writerows(log)
    (RESULTS / "sgm_params.json").write_text(json.dumps({**best, "paths": 8, "subpixel": True}, indent=2))
    print(f"\nbest on tuning split: {best}  {METRIC} = {best_s:.2f}%")
    print(f"saved {RESULTS / 'sgm_params.json'} and {RESULTS / 'tuning.csv'}")


if __name__ == "__main__":
    main()
