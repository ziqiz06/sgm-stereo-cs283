# CS283 final project: Semi-Global Matching

Re-implementation of Hirschmüller, *Stereo Processing by Semiglobal Matching and Mutual Information* (PAMI 2008).

## Setup

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Data (about 50 MB, not in the repository):
```
./get_data.sh
```
- `data/MiddEval3/trainingQ/`: Middlebury MiddEval3 training pairs, quarter res, with GT (`disp0GT.pfm`, `mask0nocc.png`)
- `data/middlebury2003/{teddy,cones}/`: the legacy 2003 pairs used in the paper (GT PNG = disparity × 4)

MC-CNN uses the satellite-trained (`dfc`) weights shipped with the `MCCNN` package.

## Code

| file | what |
|---|---|
| `stereo/datasets.py` | loaders → `{left, right, gt (NaN = unknown), nonocc, ndisp}`, PFM read/write |
| `stereo/metrics.py` | bad-X / avg error / density per region (nonocc, occ, depth boundaries, low texture), error and colour images |
| `stereo/baselines.py` | OpenCV StereoBM, StereoSGBM (8-path `MODE_HH`, raw and filtered) |
| `stereo/sgm.py` | **our SGM**: SAD cost volume → path aggregation (eq. 13–14, numba) → WTA → sub-pixel parabola |
| `tests/test_sgm.py` | aggregation vs. a literal eq. (13) implementation, synthetic shift, sub-pixel |

## Scripts (run in this order)

```
.venv/bin/python check_setup.py     # sanity checks on data + metrics, writes results/masks/
.venv/bin/python tests/test_sgm.py  # SGM correctness tests
.venv/bin/python tune_sgm.py        # tune on 8 scenes -> results/sgm_params.json
.venv/bin/python run_eval.py        # all methods x all pairs -> results/results.csv + images
.venv/bin/python summarize.py       # tables -> results/summary.md
.venv/bin/python phase1_figures.py  # figures -> results/figures/

# extension: several matching costs + a checker that picks per pixel
.venv/bin/python tests/test_fusion.py
.venv/bin/python tune_costs.py      # P1/P2 per cost (census, MI, MC-CNN) -> results/cost_params.json
.venv/bin/python run_fusion.py      # all costs, LR check, checker rules -> results/fusion_summary.md

# report
.venv/bin/python make_report_figures.py   # every report figure -> report_figures/*.pdf
latexmk -pdf final_report.tex             # ICCV 2017 template (iccv.sty, ieee.bst) + references.bib
```
`report_overleaf.zip` holds everything needed to compile the report on Overleaf.
Costs live in `stereo/costs.py` (census, hierarchical MI, MC-CNN with the satellite-trained
`dfc` weights so no Middlebury scene was seen in training); selection rules in `stereo/fusion.py`.
`run_eval.py -m sgm cv_sgbm_raw -s Teddy teddy2003` runs a subset. New methods go into `METHODS` in `run_eval.py`
as a function `pair -> float32 disparity (NaN = invalid)`.

## Conventions
- Left image is the base image; left pixel x at disparity d matches right pixel x − d.
- Error metrics count invalid pixels as errors, so sparse methods are not rewarded for abstaining; density is reported separately.
- MiddEval3 at quarter res: main threshold 0.5 px (= Middlebury's bad 2.0 at full res); 2003 images: 1 px, as in the paper's Table 1.
- Tuning split (`tune_sgm.TUNE`) and held-out split (`tune_sgm.TEST`) are separated by scene; report held-out numbers.
