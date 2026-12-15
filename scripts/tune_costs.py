"""Tune SGM's P1/P2 separately for each matching cost on the tuning split.
Costs live on different scales, so the grid is expressed in multiples of each cost's typical
contrast s = median over pixels of (median_d C - min_d C), measured on the tuning images.

Writes results/cost_params.json. Run: .venv/bin/python scripts/tune_costs.py
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
import itertools
import json
from pathlib import Path

import numpy as np

from stereo import costs, datasets, sgm
from stereo.metrics import evaluate, region_masks
from tune_sgm import TUNE

RESULTS = Path(__file__).resolve().parent.parent / "results"
A1 = [1 / 4, 1 / 2, 1, 2]
A2 = [1, 2, 4, 8, 16]


def main():
    pairs = [datasets.load(n) for n in TUNE]
    masks = [region_masks(p) for p in pairs]
    sad = json.loads((RESULTS / "sgm_params.json").read_text())
    out = {"A_sad": {"P1": sad["P1"], "P2": sad["P2"], "window": sad["window"], "mean_window": sad["mean_window"]}}

    fixed = {
        "B_census": lambda p: costs.census_cost(p["left"], p["right"], p["ndisp"]),
        "D_mccnn": lambda p: costs.mccnn_cost(p["left"], p["right"], p["ndisp"], "dfc"),
    }
    for name, fn in fixed.items():
        Cs = [fn(p) for p in pairs]
        s = float(np.median([np.median(np.median(C, 2) - C.min(2)) for C in Cs]))
        best = None
        for a1, a2 in itertools.product(A1, A2):
            if a2 <= a1:
                continue
            v = np.mean([evaluate(sgm.select_disparity(sgm.aggregate(C, a1 * s, a2 * s, 8)), p, masks=m)["nonocc"]["bad1"]
                         for C, p, m in zip(Cs, pairs, masks)])
            print(f"  {name} P1={a1}s P2={a2}s -> bad1 {v:.2f}", flush=True)
            if best is None or v < best[0]:
                best = (v, a1 * s, a2 * s)
        out[name] = {"P1": best[1], "P2": best[2], "scale": s, "tune_bad1": round(best[0], 3)}
        print(name, out[name], flush=True)
        del Cs

    # MI: P1/P2 also drive the hierarchical bootstrap, so the cost is recomputed per setting
    s = 2.8  # typical MI-table contrast measured on Teddy
    best = None
    for a1, a2 in itertools.product(A1, A2):
        if a2 <= a1:
            continue
        P1, P2 = a1 * s, a2 * s
        v = np.mean([evaluate(sgm.select_disparity(sgm.aggregate(
            costs.hmi_cost(p["left"], p["right"], p["ndisp"], P1, P2), P1, P2, 8)), p, masks=m)["nonocc"]["bad1"]
            for p, m in zip(pairs, masks)])
        print(f"  C_mi P1={a1}s P2={a2}s -> bad1 {v:.2f}", flush=True)
        if best is None or v < best[0]:
            best = (v, P1, P2)
    out["C_mi"] = {"P1": best[1], "P2": best[2], "scale": s, "tune_bad1": round(best[0], 3)}
    print("C_mi", out["C_mi"])

    (RESULTS / "cost_params.json").write_text(json.dumps(out, indent=2))
    print("saved", RESULTS / "cost_params.json")


if __name__ == "__main__":
    main()
