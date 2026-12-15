"""Candidate-selection experiment.

1. For every pair (tuning + test), run the four friends (SAD, census, MI, MC-CNN) through SGM,
   left and right, and cache disparities, LR-check masks and checker scores (results/fusion/).
2. Evaluate every selection rule (single friends, vote, each checker x {all, excl. self} x
   {no LR filter, LR filter}, perfect pick).
3. Choose the best checker rule on the TUNING pairs, then report it on the TEST pairs.

Run: .venv/bin/python scripts/run_fusion.py            (recomputes missing caches only)
     .venv/bin/python scripts/run_fusion.py --redo     (recompute everything)
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from stereo import datasets, fusion
from stereo.metrics import evaluate, region_masks
from tune_sgm import TEST, TUNE

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CACHE = RESULTS / "fusion"
REGIONS = ["nonocc", "occ", "boundary", "lowtexture"]


def cache_for(name, prm, redo):
    f = CACHE / f"{name}.npz"
    if f.exists() and not redo:
        z = np.load(f)
        return {k: z[k] for k in z.files}
    pair = datasets.load(name)
    t = time.perf_counter()
    c = fusion.candidates(pair, prm)
    print(f"  {name}: candidates in {time.perf_counter() - t:.1f}s", flush=True)
    np.savez_compressed(f, **c)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    prm = json.loads((RESULTS / "cost_params.json").read_text())
    rules = fusion.variants()

    rows = []
    for split, names in (("tune", TUNE), ("test", TEST)):
        for name in names:
            pair = datasets.load(name)
            masks = region_masks(pair)
            c = cache_for(name, prm, args.redo)
            agree = np.mean(np.ptp(c["D"], 0)[masks["nonocc"]] <= 1) * 100
            for rule, fn in rules:
                res = evaluate(fn(c, pair["gt"]), pair, masks=masks)
                rows.append(dict(split=split, scene=name, rule=rule, agree_pct=round(agree, 2),
                                 **{f"{r}_bad1": round(res[r]["bad1"], 3) for r in REGIONS},
                                 nonocc_bad0_5=round(res["nonocc"]["bad0.5"], 3),
                                 nonocc_avgerr=round(res["nonocc"]["avgerr"], 4)))

    with open(RESULTS / "fusion_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(split, rule, col, scenes=None):
        v = [r[col] for r in rows if r["split"] == split and r["rule"] == rule and (scenes is None or r["scene"] in scenes)]
        return float(np.mean(v))

    names = [r for r, _ in rules]
    checker_rules = [r for r in names if r.startswith("checker") or r.startswith("repair")]
    best_rule = min(checker_rules, key=lambda r: mean("tune", r, "nonocc_bad1"))
    singles = [r for r in names if r.startswith("single")]
    best_single = min(singles, key=lambda r: mean("tune", r, "nonocc_bad1"))

    mid = [s for s in TEST if not s.endswith("2003")]
    lines = ["# Candidate selection results", "",
             f"Best checker rule chosen on the tuning pairs: **{best_rule}**  ",
             f"Best single cost on the tuning pairs: **{best_single}**", "",
             "## Test pairs (Middlebury 2014, 7 held-out pairs): bad-1 % by region", "",
             "| rule | visible | occluded | edges | low texture | tuning (visible) |",
             "|---|---|---|---|---|---|"]
    for r in names:
        mark = "**" if r in (best_rule, best_single) else ""
        lines.append(f"| {mark}{r}{mark} | " + " | ".join(f"{mean('test', r, f'{reg}_bad1', mid):.2f}" for reg in REGIONS)
                     + f" | {mean('tune', r, 'nonocc_bad1'):.2f} |")
    lines += ["", "## Teddy / Cones 2003 (bad-1 %, visible)", "", "| rule | Teddy | Cones |", "|---|---|---|"]
    for r in singles + ["vote (median)", best_rule, "perfect pick (upper bound)"]:
        lines.append(f"| {r} | {mean('test', r, 'nonocc_bad1', ['teddy2003']):.2f} | {mean('test', r, 'nonocc_bad1', ['cones2003']):.2f} |")
    lines += ["", f"## Per test pair: {best_single} vs {best_rule} (bad-1 %, visible)", "",
              "| pair | single | selected rule | change |", "|---|---|---|---|"]
    for s in TEST:
        a = mean("test", best_single, "nonocc_bad1", [s])
        b = mean("test", best_rule, "nonocc_bad1", [s])
        lines.append(f"| {s} | {a:.2f} | {b:.2f} | {b - a:+.2f} |")
    lines += ["", f"Candidates within 1 px of each other on visible pixels (test mean): "
              f"{np.mean([r['agree_pct'] for r in rows if r['split'] == 'test' and r['rule'] == names[0] and r['scene'] in mid]):.1f}%"]
    (RESULTS / "fusion_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
