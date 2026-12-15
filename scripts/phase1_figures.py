"""Phase 1 figures for the write-up -> results/figures/

  paths_<scene>.png     1 / 2 / 4 / 8 path directions (shows scanline streaking going away)
  compare_<scene>.png   left image, GT, OpenCV BM / SGBM, our BM / SGM, with error maps

Run: .venv/bin/python scripts/phase1_figures.py
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from stereo import baselines, datasets, sgm  # noqa: E402
from stereo.metrics import error_image, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures"
PARAMS = json.loads((ROOT / "results" / "sgm_params.json").read_text())


def show(ax, img, title, vmax=None):
    if img.ndim == 3:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        m = np.ma.masked_invalid(img)
        cmap = plt.get_cmap("turbo").copy()
        cmap.set_bad("black")
        ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def label(disp, pair, thr):
    r = evaluate(disp, pair)["nonocc"]
    return f"bad{thr:g} {r[f'bad{thr:g}']:.1f}%"


def figures(scene, thr):
    pair = datasets.load(scene)
    vmax = float(np.nanmax(pair["gt"]))

    # paths ablation
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.2))
    show(axes[0], pair["left"], f"{scene} left")
    for ax, n in zip(axes[1:], (1, 2, 4, 8)):
        d = sgm.sgm(pair, **{**PARAMS, "paths": n})
        show(ax, d, f"SGM {n} path{'s' if n > 1 else ''}  ({label(d, pair, thr)})", vmax)
    fig.tight_layout()
    fig.savefig(OUT / f"paths_{scene}.png", dpi=130)
    plt.close(fig)

    # method comparison
    methods = {
        "OpenCV BM": baselines.opencv_bm(pair),
        "OpenCV SGBM (raw)": baselines.opencv_sgbm(pair, filtered=False),
        "our BM": sgm.block_matching(pair, window=9, mean_window=PARAMS["mean_window"]),
        "our SGM (8 paths)": sgm.sgm(pair, **PARAMS),
    }
    fig, axes = plt.subplots(2, 5, figsize=(17, 6))
    show(axes[0, 0], pair["left"], f"{scene} left")
    show(axes[1, 0], pair["gt"], "ground truth", vmax)
    for i, (name, d) in enumerate(methods.items(), start=1):
        show(axes[0, i], d, f"{name}  ({label(d, pair, thr)})", vmax)
        show(axes[1, i], error_image(d, pair, thr), f"errors > {thr:g}px (red), invalid (blue)")
    fig.tight_layout()
    fig.savefig(OUT / f"compare_{scene}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figures("teddy2003", 1.0)
    figures("cones2003", 1.0)
    figures("Recycle", 1.0)
    figures("Playroom", 1.0)
    print("figures written to", OUT)
