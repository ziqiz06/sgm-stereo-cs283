"""Tune OpenCV StereoSGBM (raw, 8-path) on the same tuning split as our SGM, for a fair comparison.
Writes results/sgbm_params.json. Run: .venv/bin/python scripts/tune_sgbm.py
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from stereo import datasets
from stereo.baselines import _gray, _num_disp, _to_float
from stereo.metrics import evaluate, region_masks
from tune_sgm import TUNE

RESULTS = Path(__file__).resolve().parent.parent / "results"


def sgbm(pair, block, p1m, p2m):
    s = cv2.StereoSGBM_create(minDisparity=0, numDisparities=_num_disp(pair), blockSize=block,
                              P1=p1m * block ** 2, P2=p2m * block ** 2, mode=cv2.STEREO_SGBM_MODE_HH,
                              disp12MaxDiff=-1, uniquenessRatio=0, speckleWindowSize=0, speckleRange=0)
    return _to_float(s.compute(_gray(pair["left"]), _gray(pair["right"])))


def main():
    pairs = [datasets.load(n) for n in TUNE]
    masks = [region_masks(p) for p in pairs]
    best = None
    for block, p1m, p2m in itertools.product([3, 5, 7, 9, 11], [2, 4, 8, 16], [16, 32, 64, 128]):
        if p2m <= p1m:
            continue
        s = np.mean([evaluate(sgbm(p, block, p1m, p2m), p, masks=m)["nonocc"]["bad1"] for p, m in zip(pairs, masks)])
        if best is None or s < best[0]:
            best = (s, dict(block=block, p1m=p1m, p2m=p2m))
            print(f"  new best {best[1]} -> bad1 {s:.2f}%", flush=True)
    (RESULTS / "sgbm_params.json").write_text(json.dumps(best[1], indent=2))
    print("best:", best)


if __name__ == "__main__":
    main()
