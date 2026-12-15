"""Loading Middlebury stereo pairs into one common format.

Every loader returns a dict with:
    name     str
    left     HxWx3 uint8 (BGR, as read by OpenCV)
    right    HxWx3 uint8
    gt       HxW float32 ground-truth left disparity in pixels, NaN where unknown
    nonocc   HxW bool, True where the pixel is visible in both images (and GT is known)
    ndisp    int, number of disparity levels to search (0 .. ndisp-1)
"""
from pathlib import Path
import re

import cv2
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MIDDEVAL_TRAIN_Q = DATA_DIR / "MiddEval3" / "trainingQ"
MB2003 = DATA_DIR / "middlebury2003"


def read_pfm(path):
    """Read a PFM file (Middlebury 2014 ground truth). Returns float32 array, top row first."""
    with open(path, "rb") as f:
        header = f.readline().decode().strip()
        if header not in ("Pf", "PF"):
            raise ValueError(f"{path} is not a PFM file")
        channels = 3 if header == "PF" else 1
        dims = f.readline().decode().strip()
        while dims.startswith("#"):
            dims = f.readline().decode().strip()
        w, h = map(int, dims.split())
        scale = float(f.readline().decode().strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, dtype=endian + "f4", count=w * h * channels)
    shape = (h, w, 3) if channels == 3 else (h, w)
    return np.flipud(data.reshape(shape)).astype(np.float32)


def write_pfm(path, disp):
    """Write a single-channel float disparity map as PFM (useful for Middlebury SDK)."""
    disp = np.flipud(np.asarray(disp, dtype="<f4"))
    with open(path, "wb") as f:
        f.write(b"Pf\n")
        f.write(f"{disp.shape[1]} {disp.shape[0]}\n".encode())
        f.write(b"-1.0\n")
        disp.tofile(f)


def _read_calib(path):
    calib = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            calib[k.strip()] = v.strip()
    return calib


def load_middeval3(name, root=MIDDEVAL_TRAIN_Q):
    """Load one Middlebury 2014 (MiddEval3) training pair at quarter resolution."""
    d = Path(root) / name
    left = cv2.imread(str(d / "im0.png"), cv2.IMREAD_COLOR)
    right = cv2.imread(str(d / "im1.png"), cv2.IMREAD_COLOR)
    gt = read_pfm(d / "disp0GT.pfm")
    gt[~np.isfinite(gt)] = np.nan
    mask = cv2.imread(str(d / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
    # mask0nocc: 255 = non-occluded, 128 = occluded, 0 = no ground truth
    nonocc = (mask == 255) & np.isfinite(gt)
    ndisp = int(_read_calib(d / "calib.txt")["ndisp"])
    return dict(name=name, left=left, right=right, gt=gt, nonocc=nonocc, ndisp=ndisp)


def list_middeval3(root=MIDDEVAL_TRAIN_Q):
    return sorted(p.name for p in Path(root).iterdir() if (p / "disp0GT.pfm").exists())


def occlusion_from_lr_gt(gt_left, gt_right, tol=1.0):
    """Non-occluded mask from left and right GT disparities.

    Left pixel (y, x) with disparity d lands at x - d in the right image; it is visible
    there if the right GT at that spot agrees within `tol` pixels.
    """
    h, w = gt_left.shape
    xs = np.arange(w)[None, :] - np.round(np.nan_to_num(gt_left)).astype(int)
    ys = np.repeat(np.arange(h)[:, None], w, axis=1)
    inside = (xs >= 0) & (xs < w)
    dr = np.full_like(gt_left, np.nan)
    dr[inside] = gt_right[ys[inside], xs[inside]]
    return inside & np.isfinite(gt_left) & (np.abs(gt_left - dr) <= tol)


def load_2003(name, root=MB2003):
    """Load Teddy or Cones (2003, 450x375) as used in the SGM paper: im2 = left, im6 = right.

    GT PNGs store disparity * 4; 0 means unknown. Search range 64 as in the paper.
    """
    d = Path(root) / name
    left = cv2.imread(str(d / "im2.png"), cv2.IMREAD_COLOR)
    right = cv2.imread(str(d / "im6.png"), cv2.IMREAD_COLOR)
    g2 = cv2.imread(str(d / "disp2.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    g6 = cv2.imread(str(d / "disp6.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    gt = np.where(g2 > 0, g2 / 4.0, np.nan).astype(np.float32)
    gt6 = np.where(g6 > 0, g6 / 4.0, np.nan).astype(np.float32)
    nonocc = occlusion_from_lr_gt(gt, gt6)
    return dict(name=name, left=left, right=right, gt=gt, nonocc=nonocc, ndisp=64)


def load_all():
    """All pairs with ground truth: 15 MiddEval3 training pairs + Teddy/Cones 2003."""
    pairs = [load_middeval3(n) for n in list_middeval3()]
    pairs += [load_2003(n) for n in ("teddy", "cones")]
    return pairs


def load(name):
    if name.lower() in ("teddy2003", "cones2003"):
        return load_2003(re.sub("2003$", "", name.lower()))
    return load_middeval3(name)
