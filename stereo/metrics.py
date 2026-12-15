"""Evaluation: error metrics over the whole image and over difficult regions.

Convention for predicted disparity maps: float32 HxW, NaN = invalid (no estimate).
"""
import cv2
import numpy as np


def region_masks(pair, texture_win=9, texture_std=4.0, jump=2.0, boundary_radius=4):
    """Boolean masks of the regions we report on. All are restricted to pixels with GT.

    all          every pixel with known GT
    nonocc       visible in both images
    occ          known GT but occluded in the right image
    boundary     non-occluded pixels within `boundary_radius` px of a GT depth jump > `jump`
    lowtexture   non-occluded pixels whose local intensity std (texture_win window) < texture_std
    """
    gt = pair["gt"]
    known = np.isfinite(gt)
    nonocc = pair["nonocc"] & known

    # depth boundaries: GT disparity jumps between 4-neighbours, then dilate
    g = np.nan_to_num(gt, nan=0.0)
    jumps = np.zeros_like(known)
    jumps[:, 1:] |= np.abs(np.diff(g, axis=1)) > jump
    jumps[1:, :] |= np.abs(np.diff(g, axis=0)) > jump
    k = 2 * boundary_radius + 1
    near_jump = cv2.dilate(jumps.astype(np.uint8), np.ones((k, k), np.uint8)) > 0

    # low texture: local standard deviation of the grayscale left image
    gray = cv2.cvtColor(pair["left"], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (texture_win, texture_win))
    sq = cv2.blur(gray * gray, (texture_win, texture_win))
    std = np.sqrt(np.maximum(sq - mean * mean, 0))

    return {
        "all": known,
        "nonocc": nonocc,
        "occ": known & ~pair["nonocc"],
        "boundary": nonocc & near_jump,
        "lowtexture": nonocc & (std < texture_std),
    }


def evaluate(disp, pair, thresholds=(0.5, 1.0, 2.0), masks=None):
    """Metrics per region. Returns {region: {metric: value}}.

    density     % of region pixels with a valid estimate
    badX        % of region pixels with |err| > X, counting invalid pixels as errors
                (so a sparse map cannot look good just by refusing to answer)
    badX_valid  % of *valid* region pixels with |err| > X
    avgerr      mean |err| over valid region pixels
    rms         RMS error over valid region pixels
    """
    masks = masks if masks is not None else region_masks(pair)
    gt = pair["gt"]
    valid = np.isfinite(disp)
    err = np.abs(np.where(valid, disp, 0) - np.nan_to_num(gt))
    out = {}
    for region, m in masks.items():
        n = int(m.sum())
        r = {"pixels": n}
        if n == 0:
            out[region] = r
            continue
        mv = m & valid
        nv = int(mv.sum())
        e = err[mv]
        r["density"] = 100.0 * nv / n
        for t in thresholds:
            r[f"bad{t:g}"] = 100.0 * (np.count_nonzero(e > t) + (n - nv)) / n
            r[f"bad{t:g}_valid"] = 100.0 * np.count_nonzero(e > t) / nv if nv else np.nan
        r["avgerr"] = float(e.mean()) if nv else np.nan
        r["rms"] = float(np.sqrt((e ** 2).mean())) if nv else np.nan
        out[region] = r
    return out


def error_image(disp, pair, threshold=1.0):
    """BGR visualisation: black = correct, red = wrong (> threshold), blue = invalid,
    gray = occluded, white = no GT."""
    gt = pair["gt"]
    h, w = gt.shape
    img = np.full((h, w, 3), 255, np.uint8)
    known = np.isfinite(gt)
    valid = np.isfinite(disp)
    wrong = valid & known & (np.abs(np.nan_to_num(disp) - np.nan_to_num(gt)) > threshold)
    img[known] = (0, 0, 0)
    img[known & ~pair["nonocc"]] = (128, 128, 128)
    img[wrong] = (0, 0, 255)
    img[known & ~valid] = (255, 0, 0)
    return img


def colorize(disp, vmax=None):
    """Disparity -> BGR image (turbo colormap); invalid pixels are black."""
    valid = np.isfinite(disp)
    vmax = vmax or (np.nanmax(disp) if valid.any() else 1.0)
    d8 = np.clip(np.nan_to_num(disp) / vmax * 255, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
    img[~valid] = 0
    return img
