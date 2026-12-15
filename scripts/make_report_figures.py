"""All figures used in final_report.tex -> report/figures/  (PDF, vector where possible)

Needs the cached results from run_eval.py and run_fusion.py.
Run: .venv/bin/python scripts/make_report_figures.py
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from stereo import datasets, fusion  # noqa: E402
from stereo.datasets import read_pfm  # noqa: E402
from stereo.metrics import evaluate  # noqa: E402
from tune_sgm import TEST  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
MID_TEST = [s for s in TEST if not s.endswith("2003")]

# reference categorical palette (light mode), fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "pdf.fonttype": 42,
})
COL = 3.25   # one ICCV column, inches
PAGE = 6.875  # full text width


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def disp_show(ax, d, vmax, title):
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("black")
    ax.imshow(np.ma.masked_invalid(d), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=7, pad=2)
    ax.axis("off")


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def bad1(d, pair):
    return evaluate(d, pair)["nonocc"]["bad1"]


def fusion_means():
    rows = list(csv.DictReader(open(RES / "fusion_results.csv")))
    out = {}
    for r in rows:
        if r["split"] == "test" and r["scene"] in MID_TEST:
            out.setdefault(r["rule"], []).append(r)
    return {k: {c: np.mean([float(x[c]) for x in v]) for c in
                ("nonocc_bad1", "occ_bad1", "boundary_bad1", "lowtexture_bad1")} for k, v in out.items()}, rows


# ---------------------------------------------------------------- 1. pipeline diagram
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(PAGE, 1.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    paper, mine = "#dbe9fa", "#fde3d3"

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=INK2, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))

    box(0.5, 11, 9, 8, "rectified\nstereo\npair", "#f2f2f2")
    costs = ["block matching\n(SAD, 5x5)", "census\n(7x7, 5x5 sum)", "mutual info.\n(HMI, paper)", "MC-CNN\n(pretrained)"]
    ys = [23.5, 16.2, 8.9, 1.6]
    for c, y in zip(costs, ys):
        box(14, y, 14, 5.4, c, mine if c != costs[2] else paper)
        arrow(10.2, 15, 13.4, y + 2.7)
        box(32.5, y, 15, 5.4, "SGM, 8 paths;\nWTA, sub-pixel", paper)
        arrow(28.6, y + 2.7, 32.4, y + 2.7)
        box(52, y, 12, 5.4, "left-right\ncheck", paper)
        arrow(47.6, y + 2.7, 51.4, y + 2.7)
        arrow(64.6, y + 2.7, 68.4, 15)
    box(69, 4.5, 16, 21, "repair (ours):\nkeep census where\nit passes LR;\nelse MC-CNN raw\ncost ranks the\nother consistent\ncandidates (none:\nkeep census)", mine)
    arrow(85.6, 15, 89, 15)
    box(89.6, 11, 9.8, 8, "final\ndisparity", "#f2f2f2")
    ax.add_patch(FancyBboxPatch((14, -3.2), 3, 1.6, boxstyle="round,pad=0.2", fc=paper, ec=INK2, lw=0.5))
    ax.text(17.8, -2.4, "from the paper", va="center", fontsize=6.5)
    ax.add_patch(FancyBboxPatch((33, -3.2), 3, 1.6, boxstyle="round,pad=0.2", fc=mine, ec=INK2, lw=0.5))
    ax.text(36.8, -2.4, "added in this project", va="center", fontsize=6.5)
    ax.set_ylim(-4, 30)
    fig.savefig(OUT / "pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- 2. number of paths
def fig_paths(scene="teddy2003"):
    pair = datasets.load(scene)
    vmax = float(np.nanmax(pair["gt"]))
    fig, axes = plt.subplots(1, 5, figsize=(PAGE, 1.35))
    axes[0].imshow(rgb(pair["left"]))
    axes[0].set_title("left image (Teddy)", fontsize=7, pad=2)
    axes[0].axis("off")
    for ax, (n, d) in zip(axes[1:], [(1, "sgm_1path"), (2, "sgm_2path"), (4, "sgm_4path"), (8, "sgm")]):
        disp = read_pfm(RES / d / f"{scene}.pfm")
        disp_show(ax, disp, vmax, f"{n} path{'s' if n > 1 else ''}: bad-1 {bad1(disp, pair):.1f}%")
    fig.subplots_adjust(wspace=0.03, left=0, right=1, top=0.86, bottom=0)
    fig.savefig(OUT / "paths.pdf", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 3. qualitative comparison
def fig_qualitative(scene="Teddy"):
    pair = datasets.load(scene)
    c = dict(np.load(RES / "fusion" / f"{scene}.npz"))
    vmax = float(np.nanmax(pair["gt"]))
    rep, _ = fusion.select_repair(c, 1, 3)
    panels = [
        ("OpenCV SGBM", read_pfm(RES / "cv_sgbm_tuned" / f"{scene}.pfm")),
        ("SGM + block matching", c["D"][0]),
        ("SGM + census", c["D"][1]),
        ("SGM + mutual info.", c["D"][2]),
        ("SGM + MC-CNN", c["D"][3]),
        ("census + repair (ours)", rep),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(PAGE, 2.5))
    axes[0, 0].imshow(rgb(pair["left"]))
    axes[0, 0].set_title(f"left image ({scene})", fontsize=7, pad=2)
    axes[0, 0].axis("off")
    disp_show(axes[1, 0], pair["gt"], vmax, "ground truth")
    for ax, (name, d) in zip(list(axes[0, 1:]) + list(axes[1, 1:]), panels):
        disp_show(ax, d, vmax, f"{name}: {bad1(d, pair):.1f}%")
    fig.subplots_adjust(wspace=0.03, hspace=0.14, left=0, right=1, top=0.93, bottom=0)
    fig.savefig(OUT / "qualitative.pdf", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 4. bad-1 by region
def fig_regions(means):
    rules = [("block matching", "single block matching"), ("census", "single census"),
             ("mutual info.", "single mutual information"), ("MC-CNN", "single MC-CNN"),
             ("median vote + LR", "vote (median) + LR filter"),
             ("census + repair (ours)", "repair census via checker MC-CNN"),
             ("oracle (lower bound)", "perfect pick (upper bound)")]
    regions = [("visible", "nonocc_bad1", BLUE), ("depth edges", "boundary_bad1", ORANGE),
               ("low texture", "lowtexture_bad1", AQUA)]
    fig, ax = plt.subplots(figsize=(COL, 2.8))
    h = 0.26
    y = np.arange(len(rules))[::-1]
    for i, (lab, col, colr) in enumerate(regions):
        vals = [means[r][col] for _, r in rules]
        ax.barh(y + (1 - i) * h, vals, height=h - 0.03, color=colr, label=lab)
        if lab == "visible":
            for yy, v in zip(y, vals):
                ax.text(v + 0.6, yy + h, f"{v:.1f}", va="center", fontsize=6, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in rules])
    ax.set_xlabel("bad-1 (% of pixels, 7 held-out pairs)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, handlelength=1.2, columnspacing=1.0)
    clean(ax)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "regions.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- 5. OpenCV comparison
def fig_opencv():
    # numbers from results/opencv_final_comparison.txt (7 held-out Middlebury 2014 pairs)
    methods = ["OpenCV SGBM", "SGM + block\nmatching", "SGM + census", "census +\nrepair (ours)"]
    blank = [29.75, 24.10, 17.26, 16.51]
    shared = [18.99, 21.53, 15.00, 14.51]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    y = np.arange(len(methods))[::-1]
    ax.barh(y + 0.19, blank, height=0.34, color=BLUE, label="all visible pixels (missing = wrong)")
    ax.barh(y - 0.19, shared, height=0.34, color=ORANGE, label="visible pixels OpenCV answers")
    for yy, a, b in zip(y, blank, shared):
        ax.text(a + 0.4, yy + 0.19, f"{a:.1f}", va="center", fontsize=6)
        ax.text(b + 0.4, yy - 0.19, f"{b:.1f}", va="center", fontsize=6)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("bad-1 (%)")
    ax.set_xlim(0, 36)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=6,
               handlelength=1.2, columnspacing=1.0)
    clean(ax)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "opencv.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- 6. per-pair change
def fig_perpair(rows):
    get = {(r["scene"], r["rule"]): float(r["nonocc_bad1"]) for r in rows if r["split"] == "test"}
    scenes = TEST
    delta = [get[(s, "repair census via checker MC-CNN")] - get[(s, "single census")] for s in scenes]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    x = np.arange(len(scenes))
    ax.bar(x, delta, color=[BLUE if d < 0 else ORANGE for d in delta], width=0.62)
    for xx, d in zip(x, delta):
        ax.text(xx, d + (-0.08 if d < 0 else 0.05), f"{d:+.2f}", ha="center",
                va="top" if d < 0 else "bottom", fontsize=6)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvline(len(MID_TEST) - 0.5, color=INK2, lw=0.6, ls="--")
    ax.text(len(MID_TEST) - 0.6, 0.35, "Held-out MiddEval3", ha="right", fontsize=6, color=INK2)
    ax.text(len(MID_TEST) - 0.4, 0.35, "Legacy", ha="left", fontsize=6, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("teddy2003", "Teddy (2003)").replace("cones2003", "Cones (2003)") for s in scenes], rotation=35, ha="right", fontsize=6)
    ax.set_ylabel("change in bad-1\n(points; < 0 is better)")
    ax.set_ylim(min(delta) - 0.45, 0.55)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "perpair.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- 7. what the repair step does
def fig_repair(scene="PianoL"):
    pair = datasets.load(scene)
    c = dict(np.load(RES / "fusion" / f"{scene}.npz"))
    gt, vis = pair["gt"], pair["nonocc"]
    base = c["D"][1]
    rep, changed = fusion.select_repair(c, 1, 3)

    def wrong(d):
        return np.abs(np.nan_to_num(d) - np.nan_to_num(gt)) > 1

    def err_rgb(d):
        img = np.full(gt.shape + (3,), 255, np.uint8)
        known = np.isfinite(gt)
        img[known] = 0
        img[known & ~vis] = 110
        img[known & vis & wrong(d)] = (236, 70, 71)
        return img

    lrfail = ~c["lr"][1]
    ok = np.isfinite(gt) & vis
    cm = np.full(gt.shape + (3,), 255, np.uint8)
    cm[np.isfinite(gt)] = 225
    cm[changed] = 150
    cm[changed & ok & wrong(base) & ~wrong(rep)] = (37, 125, 224)   # fixed
    cm[changed & ok & ~wrong(base) & wrong(rep)] = (244, 114, 48)   # broken
    fixed = int((changed & ok & wrong(base) & ~wrong(rep)).sum())
    broken = int((changed & ok & ~wrong(base) & wrong(rep)).sum())

    lr = np.full(gt.shape + (3,), 255, np.uint8)
    lr[lrfail] = 0

    fig, axes = plt.subplots(1, 5, figsize=(PAGE, 1.45))
    panels = [(rgb(pair["left"]), f"left image ({scene})"),
              (err_rgb(base), f"census errors: {bad1(base, pair):.1f}%"),
              (lr, f"fails LR check ({lrfail.mean() * 100:.0f}% of px)"),
              (cm, f"changed: {fixed} fixed (blue),\n{broken} broken (orange)"),
              (err_rgb(rep), f"after repair: {bad1(rep, pair):.1f}%")]
    for ax, (img, t) in zip(axes, panels):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(t, fontsize=6.5, pad=2)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.03, left=0, right=1, top=0.8, bottom=0)
    fig.savefig(OUT / "repair.pdf", dpi=200)
    plt.close(fig)
    return fixed, broken


# ---------------------------------------------------------------- 8. tuning landscape (P1, P2)
def fig_tuning():
    rows = list(csv.DictReader(open(RES / "tuning.csv")))
    best_w, best_m = 5, 9
    sel = [r for r in rows if int(r["window"]) == best_w and int(r["mean_window"]) == best_m
           and r["adaptive_p2"] == "False"]
    p1s = sorted({float(r["P1"]) for r in sel})
    p2s = sorted({float(r["P2"]) for r in sel})
    grid = np.full((len(p1s), len(p2s)), np.nan)
    for r in sel:
        grid[p1s.index(float(r["P1"])), p2s.index(float(r["P2"]))] = float(r["bad1"])
    fig, ax = plt.subplots(figsize=(COL, 1.7))
    im = ax.imshow(grid, cmap="Blues_r", aspect="auto")
    for i in range(len(p1s)):
        for j in range(len(p2s)):
            if np.isfinite(grid[i, j]):
                v = grid[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if v < np.nanmin(grid) + 0.5 * np.nanmax(grid - np.nanmin(grid)) else INK)
    ax.set_xticks(range(len(p2s)))
    ax.set_xticklabels([f"{p:g}" for p in p2s])
    ax.set_yticks(range(len(p1s)))
    ax.set_yticklabels([f"{p:g}" for p in p1s])
    ax.set_xlabel("P2")
    ax.set_ylabel("P1")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("bad-1 on tuning pairs (%)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "tuning.pdf")
    plt.close(fig)
    return len(sel)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    means, rows = fusion_means()
    fig_pipeline()
    fig_paths()
    fig_qualitative()
    fig_regions(means)
    fig_opencv()
    fig_perpair(rows)
    print("repair PianoL fixed/broken:", fig_repair())
    print("tuning cells:", fig_tuning())
    print("written:", sorted(p.name for p in OUT.iterdir()))
