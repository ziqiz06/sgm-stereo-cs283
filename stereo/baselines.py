"""OpenCV baselines: StereoBM (block matching) and StereoSGBM (semi-global matching).

Each function takes a pair dict (see datasets.py) and returns a float32 disparity map
with NaN where OpenCV gives no estimate.

Two SGBM settings, so they line up with the stages of our own implementation:
    sgbm_raw   8-path SGM, no post-filtering   -> compare with our core SGM (Phase 1)
    sgbm_full  8-path SGM + uniqueness, left-right check, speckle (peak) filter
               -> compare with our SGM + post-processing (Phase 2)
"""
import cv2
import numpy as np


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _num_disp(pair):
    # OpenCV wants a multiple of 16
    return int(np.ceil(pair["ndisp"] / 16.0) * 16)


def _to_float(raw, min_disp=0):
    disp = raw.astype(np.float32) / 16.0          # OpenCV returns fixed-point disparity * 16
    disp[raw < (min_disp * 16)] = np.nan          # invalid pixels come back as (min_disp - 1) * 16
    return disp


def opencv_bm(pair, block_size=11):
    bm = cv2.StereoBM_create(numDisparities=_num_disp(pair), blockSize=block_size)
    return _to_float(bm.compute(_gray(pair["left"]), _gray(pair["right"])))


def opencv_sgbm(pair, block_size=5, filtered=True, mode=cv2.STEREO_SGBM_MODE_HH, p1m=8, p2m=32):
    """mode=HH uses all 8 paths as in the paper; OpenCV's default SGBM uses only 5.
    P1 = p1m * block^2, P2 = p2m * block^2 (8 and 32 are OpenCV's documented defaults)."""
    cn = 1  # grayscale input
    kw = dict(
        minDisparity=0,
        numDisparities=_num_disp(pair),
        blockSize=block_size,
        P1=p1m * cn * block_size ** 2,
        P2=p2m * cn * block_size ** 2,
        mode=mode,
    )
    if filtered:
        kw.update(disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2)
    else:
        kw.update(disp12MaxDiff=-1, uniquenessRatio=0, speckleWindowSize=0, speckleRange=0)
    sgbm = cv2.StereoSGBM_create(**kw)
    return _to_float(sgbm.compute(_gray(pair["left"]), _gray(pair["right"])))


def _tuned():
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parent.parent / "results" / "sgbm_params.json"
    return json.loads(f.read_text()) if f.exists() else dict(block=5, p1m=8, p2m=32)


METHODS = {
    "cv_bm": opencv_bm,
    "cv_sgbm_raw": lambda p: opencv_sgbm(p, filtered=False),
    "cv_sgbm_full": lambda p: opencv_sgbm(p, filtered=True),
    # same tuning split and objective as our SGM (tune_sgbm.py)
    "cv_sgbm_tuned": lambda p: (lambda t: opencv_sgbm(p, block_size=t["block"], filtered=False,
                                                      p1m=t["p1m"], p2m=t["p2m"]))(_tuned()),
}
