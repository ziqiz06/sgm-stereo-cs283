"""Run stereo methods on all ground-truth pairs, save disparity/error images and a CSV.

Usage:
    .venv/bin/python scripts/run_eval.py                       # all OpenCV baselines, all pairs
    .venv/bin/python scripts/run_eval.py -m cv_sgbm_full -s Teddy teddy2003

To add your own method, register a function pair -> disparity (float32, NaN = invalid)
in METHODS below (e.g. METHODS["sgm"] = my_sgm).
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from stereo import datasets, sgm
from stereo.baselines import METHODS as BASELINES
from stereo.metrics import colorize, error_image, evaluate, region_masks

RESULTS = Path(__file__).resolve().parent.parent / "results"

# tuned core-SGM parameters (from tune_sgm.py); fall back to defaults if not tuned yet
_params_file = RESULTS / "sgm_params.json"
SGM_PARAMS = json.loads(_params_file.read_text()) if _params_file.exists() else dict(sgm.DEFAULTS)
_mw = SGM_PARAMS.get("mean_window", 0)

METHODS = dict(BASELINES)
METHODS.update({
    # our block matching (WTA on the cost volume, no aggregation)
    "bm": lambda p: sgm.block_matching(p, window=9, mean_window=_mw),
    # our core SGM, tuned, 8 paths
    "sgm": lambda p: sgm.sgm(p, **SGM_PARAMS),
    # ablations
    "sgm_1path": lambda p: sgm.sgm(p, **{**SGM_PARAMS, "paths": 1}),
    "sgm_2path": lambda p: sgm.sgm(p, **{**SGM_PARAMS, "paths": 2}),
    "sgm_4path": lambda p: sgm.sgm(p, **{**SGM_PARAMS, "paths": 4}),
    "sgm_nosubpix": lambda p: sgm.sgm(p, **{**SGM_PARAMS, "subpixel": False}),
    "sgm_plainsad": lambda p: sgm.sgm(p, **{**SGM_PARAMS, "mean_window": 0}),
})
REGIONS = ["nonocc", "all", "occ", "boundary", "lowtexture"]


def bad_threshold(pair):
    # Middlebury 2014 standard is bad 2.0 at full res = 0.5 px at quarter res.
    # The 2003 images (as in the paper's Table 1) use 1 px.
    return 1.0 if pair["name"] in ("teddy", "cones") else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--methods", nargs="+", default=list(METHODS))
    ap.add_argument("-s", "--scenes", nargs="+", default=None,
                    help="MiddEval3 names (e.g. Teddy) or teddy2003 / cones2003")
    args = ap.parse_args()

    pairs = datasets.load_all() if args.scenes is None else [datasets.load(s) for s in args.scenes]
    rows = []
    for pair in pairs:
        masks = region_masks(pair)
        vmax = float(np.nanmax(pair["gt"]))
        tag = pair["name"] + ("2003" if pair["name"] in ("teddy", "cones") else "")
        for mname in args.methods:
            fn = METHODS[mname]
            t0 = time.perf_counter()
            disp = fn(pair)
            runtime = time.perf_counter() - t0

            out = RESULTS / mname
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{tag}_disp.png"), colorize(disp, vmax))
            cv2.imwrite(str(out / f"{tag}_err.png"), error_image(disp, pair, bad_threshold(pair)))
            datasets.write_pfm(out / f"{tag}.pfm", np.nan_to_num(disp, nan=np.inf))

            res = evaluate(disp, pair, masks=masks)
            for region in REGIONS:
                r = res[region]
                rows.append(dict(method=mname, scene=tag, region=region, runtime_s=round(runtime, 4),
                                 bad_thresh=bad_threshold(pair),
                                 **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
            r = res["nonocc"]
            b = f"bad{bad_threshold(pair):g}"
            print(f"{tag:14s} {mname:14s} nonocc {b}={r[b]:6.2f}%  avgerr={r['avgerr']:6.2f}  "
                  f"density={r['density']:6.2f}%  time={runtime:6.3f}s")

    RESULTS.mkdir(exist_ok=True)
    csv_path = RESULTS / "results.csv"
    # merge: keep earlier rows for (method, scene) pairs that were not rerun now
    if csv_path.exists():
        done = {(r["method"], r["scene"]) for r in rows}
        old = [r for r in csv.DictReader(open(csv_path)) if (r["method"], r["scene"]) not in done]
        rows = old + rows
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # summary: mean over MiddEval3 scenes per method and region
    print("\nMean over MiddEval3 training (quarter res), bad0.5 counts invalid as error:")
    print(f"{'method':14s} " + " ".join(f"{r:>11s}" for r in REGIONS) + "   density  time")
    for mname in args.methods:
        sel = [r for r in rows if r["method"] == mname and not r["scene"].endswith("2003")]
        if not sel:
            continue
        cells = [np.mean([float(r["bad0.5"]) for r in sel if r["region"] == reg and r.get("bad0.5") not in (None, "")])
                 for reg in REGIONS]
        dens = np.mean([float(r["density"]) for r in sel if r["region"] == "nonocc"])
        t = np.mean([float(r["runtime_s"]) for r in sel if r["region"] == "nonocc"])
        print(f"{mname:14s} " + " ".join(f"{c:11.2f}" for c in cells) + f"   {dens:6.1f}%  {t:.3f}s")
    print(f"\nWrote {csv_path} and images under {RESULTS}/<method>/")


if __name__ == "__main__":
    main()
