"""Turn results/results.csv into markdown tables: results/summary.md

Run after run_eval.py: .venv/bin/python scripts/summarize.py
"""
import sys  # noqa: E402
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))  # repo root, for `import stereo`
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from tune_sgm import TEST, TUNE

RESULTS = Path(__file__).resolve().parent.parent / "results"
REGIONS = ["nonocc", "all", "occ", "boundary", "lowtexture"]
# Table 1(a) of the paper: bad-1.0 % in non-occluded areas (SGM = HMI cost + peak filter + interpolation)
PAPER = {"teddy2003": {"SGM (paper)": 6.02, "C-SGM (paper)": 5.14},
         "cones2003": {"SGM (paper)": 3.06, "C-SGM (paper)": 2.77}}


def load():
    rows = list(csv.DictReader(open(RESULTS / "results.csv")))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def table(rows, scenes, metric, title):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    by = defaultdict(list)
    for r in rows:
        if r["scene"] in scenes and metric in r and r[metric] != "":
            by[(r["method"], r["region"])].append(r[metric])
    dens = defaultdict(list)
    times = defaultdict(list)
    for r in rows:
        if r["scene"] in scenes and r["region"] == "nonocc":
            dens[r["method"]].append(r["density"])
            times[r["method"]].append(r["runtime_s"])
    out = [f"### {title}", "", "| method | " + " | ".join(REGIONS) + " | density | time (s) |",
           "|---" * (len(REGIONS) + 3) + "|"]
    for m in methods:
        if not by[(m, "nonocc")]:
            continue
        cells = [f"{np.mean(by[(m, reg)]):.2f}" for reg in REGIONS]
        out.append(f"| {m} | " + " | ".join(cells) + f" | {np.mean(dens[m]):.1f}% | {np.mean(times[m]):.2f} |")
    return "\n".join(out) + "\n"


def paper_table(rows):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    out = ["### Teddy / Cones 2003 vs. the paper (bad-1.0 %, non-occluded)", "",
           "| method | Teddy | Cones |", "|---|---|---|"]
    for name in ("SGM (paper)", "C-SGM (paper)"):
        out.append(f"| **{name}** | {PAPER['teddy2003'][name]:.2f} | {PAPER['cones2003'][name]:.2f} |")
    for m in methods:
        v = {r["scene"]: r["bad1"] for r in rows if r["method"] == m and r["region"] == "nonocc"
             and r["scene"] in PAPER}
        if len(v) == 2:
            out.append(f"| {m} | {v['teddy2003']:.2f} | {v['cones2003']:.2f} |")
    return "\n".join(out) + "\n"


def main():
    rows = load()
    test_mid = [s for s in TEST if not s.endswith("2003")]
    parts = [
        "# Phase 1 results (quarter resolution)\n",
        "Error metrics count invalid pixels as errors; density = % of pixels with an estimate.\n",
        table(rows, test_mid, "bad0.5", f"Held-out scenes ({', '.join(test_mid)}): bad-0.5 %"),
        table(rows, test_mid, "bad1", "Held-out scenes: bad-1.0 %"),
        table(rows, test_mid, "avgerr", "Held-out scenes: mean abs error (px, valid pixels)"),
        table(rows, TUNE, "bad1", f"Tuning scenes ({', '.join(TUNE)}): bad-1.0 % (optimistic for sgm)"),
        paper_table(rows),
    ]
    (RESULTS / "summary.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
