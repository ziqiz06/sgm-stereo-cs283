# Semi-Global Matching Revisited

CS283 final project (Harvard). This project re-implements Hirschmüller's *Stereo Processing by Semiglobal Matching and
Mutual Information* (PAMI 2008), compares four matching costs inside the same SGM, and tests a
**repair** step. Repair keeps census where it passes the left–right check. Elsewhere, a pretrained
MC-CNN picks the best of the other costs' consistent estimates.

📄 **Report:** [`report/final_report.pdf`](report/final_report.pdf)

## Results

Results are averaged over the 7 held-out MiddEval3 pairs at quarter resolution. Each number is
bad-1: the % of visible pixels whose error is more than 1 px.

| method | bad-1 |
|---|---|
| OpenCV `StereoSGBM`, tuned (missing pixels count as errors) | 29.8 |
| SGM + SAD (block matching) | 24.1 |
| SGM + mutual information (the paper's cost) | 30.0 |
| SGM + MC-CNN | 19.9 |
| SGM + census | 17.3 |
| **census + repair (extension)** | **16.5** |
| oracle: best of the 4 estimates per pixel, uses ground truth | 10.3 |

## Repository layout

```
stereo/          the library
  sgm.py           SAD cost, path aggregation (eq. 13–14, Numba), winner-takes-all, sub-pixel
  costs.py         census, hierarchical mutual information, MC-CNN
  fusion.py        left–right check, judges, repair rule, oracle
  baselines.py     OpenCV StereoBM / StereoSGBM
  datasets.py      Middlebury loaders
  metrics.py       bad-X, error by region (visible, occluded, depth edges, low texture)
scripts/         tuning, evaluation and figure scripts (run order below)
tests/           unit tests (aggregation vs. a literal implementation, synthetic shifts, LR check, repair)
results/         small result tables: *.csv, *.md, tuned parameters *.json
report/          final_report.tex/.pdf, references.bib, ICCV 2017 template, figures/
get_data.sh      downloads the Middlebury data (about 50 MB) into data/
```

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./get_data.sh
```

The script downloads two datasets:
- the MiddEval3 training pairs at quarter resolution, into `data/MiddEval3/trainingQ/`
- the legacy Teddy and Cones pairs from 2003, into `data/middlebury2003/`

MC-CNN uses the satellite-trained (`dfc`) weights that ship with the `MCCNN` package, so it never
saw a Middlebury image during training.

## Reproducing the results

Run from the repository root. Every script writes into `results/` or `report/figures/`.

```
.venv/bin/python tests/test_sgm.py              # correctness tests
.venv/bin/python tests/test_fusion.py

.venv/bin/python scripts/tune_sgm.py            # tune SAD + SGM on the 8 tuning pairs -> results/sgm_params.json
.venv/bin/python scripts/tune_sgbm.py           # tune OpenCV SGBM                   -> results/sgbm_params.json
.venv/bin/python scripts/run_eval.py            # core SGM, ablations, OpenCV        -> results/results.csv
.venv/bin/python scripts/summarize.py           # Table 1                            -> results/summary.md

.venv/bin/python scripts/tune_costs.py          # P1/P2 for census, MI, MC-CNN       -> results/cost_params.json
.venv/bin/python scripts/run_fusion.py          # costs, judges, repair (Tables 2–3) -> results/fusion_summary.md

.venv/bin/python scripts/make_report_figures.py # all report figures                 -> report/figures/
cd report && latexmk -pdf final_report.tex      # build the PDF
```

The tuning scripts are optional, because the tuned parameters are already saved in `results/*.json`.
`run_eval.py -m sgm -s Teddy` runs a single method on a single pair.

## Conventions

- The left image is the base image: left pixel *x* at disparity *d* matches right pixel *x − d*.
- Pixels without an estimate count as errors. The OpenCV comparison is also reported on only the pixels OpenCV answers.
- Parameters are chosen on the tuning pairs only (`TUNE` in `scripts/tune_sgm.py`). All reported numbers come from the held-out pairs (`TEST`).
