"""Sanity checks for the data and metrics. Run: .venv/bin/python scripts/check_setup.py

1. Ground truth scored against itself must give 0% error and 100% density.
2. Region masks are non-empty and print their sizes.
3. Writes results/masks/<scene>_masks.png (left image | nonocc | boundary | lowtexture) to eyeball.
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
from pathlib import Path

import cv2
import numpy as np

from stereo import datasets
from stereo.metrics import evaluate, region_masks

out = Path(__file__).resolve().parent.parent / "results" / "masks"
out.mkdir(parents=True, exist_ok=True)

for pair in datasets.load_all():
    masks = region_masks(pair)
    res = evaluate(pair["gt"].copy(), pair, masks=masks)
    assert res["all"]["bad0.5"] == 0 and res["all"]["density"] == 100, pair["name"]
    n = masks["all"].sum()
    sizes = "  ".join(f"{k}={100 * v.sum() / n:5.1f}%" for k, v in masks.items() if k != "all")
    h, w = pair["gt"].shape
    print(f"{pair['name']:12s} {w}x{h} ndisp={pair['ndisp']:3d}  {sizes}")

    tiles = [pair["left"]] + [cv2.cvtColor(masks[k].astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
                              for k in ("nonocc", "boundary", "lowtexture")]
    cv2.imwrite(str(out / f"{pair['name']}_masks.png"), np.hstack(tiles))

# 2003 occlusion: compare our LR-derived mask with Middlebury's occl.png
for s in ("teddy", "cones"):
    pair = datasets.load_2003(s)
    occl = cv2.imread(str(datasets.MB2003 / s / "occl.png"), cv2.IMREAD_GRAYSCALE)
    agree = np.mean((occl > 0) == pair["nonocc"]) * 100
    print(f"{s}: our non-occluded mask agrees with occl.png (white = visible) on {agree:.1f}% of pixels")

print("\nAll checks passed. Mask images in", out)
