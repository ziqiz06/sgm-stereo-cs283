"""Matching costs ("friends"). Every function returns a raw cost volume C[y, x, d]
(float32, lower = better match, d = 0 .. ndisp-1, left pixel x matches right pixel x - d),
i.e. the score *before* SGM smoothing.

    A  block SAD        sgm.sad_cost_volume (5x5, local-mean removed)
    B  census           census_cost
    C  mutual info      hmi_cost  (hierarchical MI, paper Sec. 2.1; needs SGM to bootstrap)
    D  MC-CNN           mccnn_cost (pretrained network, CNES implementation)
"""
import cv2
import numpy as np

from . import sgm


def _fill_left_border(C):
    """Columns x < d have no match in the right image: copy the cost of the largest valid d."""
    w, D = C.shape[1], C.shape[2]
    for x in range(min(D - 1, w)):
        C[:, x, x + 1:] = C[:, x, x:x + 1]
    return C


# ---------------------------------------------------------------- B: census


def census_transform(gray, win=7):
    """Bit string per pixel: bit = neighbour darker than centre, over a win x win window."""
    h, w = gray.shape
    r = win // 2
    p = cv2.copyMakeBorder(gray, r, r, r, r, cv2.BORDER_REFLECT)
    bits = np.zeros((h, w), np.uint64)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            nb = p[r + dy:r + dy + h, r + dx:r + dx + w]
            bits = (bits << np.uint64(1)) | (nb < gray).astype(np.uint64)
    return bits


def census_cost(left, right, ndisp, win=7, agg=5):
    """Hamming distance between census strings, averaged over an agg x agg block."""
    cl = census_transform(sgm.to_gray(left), win)
    cr = census_transform(sgm.to_gray(right), win)
    h, w = cl.shape
    C = np.empty((h, w, ndisp), np.float32)
    for d in range(ndisp):
        ham = np.empty((h, w), np.float32)
        ham[:, d:] = np.bitwise_count(cl[:, d:] ^ cr[:, :w - d]) if d else np.bitwise_count(cl ^ cr)
        if d:
            ham[:, :d] = ham[:, d:d + 1]
        C[:, :, d] = cv2.blur(ham, (agg, agg), borderType=cv2.BORDER_REFLECT) if agg > 1 else ham
    return _fill_left_border(C)


# ---------------------------------------------------------------- C: hierarchical mutual information


def mi_table(L8, R8, D):
    """Cost table T[i, k] = -mi(i, k) from correspondences given by disparity D (eq. 5-9).

    L8, R8 uint8 images, D integer disparity of the left image. Constant factors (1/n) are
    dropped: they only rescale the cost, which P1/P2 tuning absorbs."""
    h, w = L8.shape
    xs = np.arange(w)[None, :] - D
    ok = (xs >= 0) & (xs < w)
    ys = np.broadcast_to(np.arange(h)[:, None], (h, w))
    i = L8[ok].astype(np.int64)
    k = R8[ys[ok], xs[ok]].astype(np.int64)
    P = np.bincount(i * 256 + k, minlength=256 * 256).reshape(256, 256).astype(np.float64)
    P /= max(P.sum(), 1)

    def h_of(Pm, ksize):
        g = cv2.GaussianBlur(Pm, ksize, 1.0)
        return cv2.GaussianBlur(-np.log(np.maximum(g, 1e-9)), ksize, 1.0)

    h12 = h_of(P, (7, 7))
    h1 = h_of(P.sum(1)[:, None], (1, 7))[:, 0]
    h2 = h_of(P.sum(0)[None, :], (7, 1))[0]
    T = -(h1[:, None] + h2[None, :] - h12)  # cost = -mi
    return (T - T.min()).astype(np.float32)


def mi_cost_from_table(L8, R8, T, ndisp):
    h, w = L8.shape
    C = np.empty((h, w, ndisp), np.float32)
    for d in range(ndisp):
        C[:, d:, d] = T[L8[:, d:], R8[:, :w - d]] if d else T[L8, R8]
        if d:
            C[:, :d, d] = C[:, d:d + 1, d]
    return _fill_left_border(C)


def hmi_cost(left, right, ndisp, P1, P2, levels=(16, 8, 4, 2, 1), first_iters=3, seed=0):
    """Hierarchical MI (paper Sec. 2.1): start at 1/16 resolution from a random disparity,
    iterate 3x there, then at each finer level estimate the MI table from the up-scaled
    disparity of the level below. Returns the full-resolution raw cost volume."""
    Lg = sgm.to_gray(left).astype(np.uint8)
    Rg = sgm.to_gray(right).astype(np.uint8)
    h, w = Lg.shape
    rng = np.random.default_rng(seed)
    D = None
    for li, f in enumerate(levels):
        size = (max(8, round(w / f)), max(8, round(h / f)))
        Lf = cv2.resize(Lg, size, interpolation=cv2.INTER_AREA) if f > 1 else Lg
        Rf = cv2.resize(Rg, size, interpolation=cv2.INTER_AREA) if f > 1 else Rg
        nd = max(2, int(np.ceil(ndisp / f)))
        if D is None:
            D = rng.integers(0, nd, size=Lf.shape)
            iters = first_iters
        else:
            D = cv2.resize(D.astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
            D = np.clip(np.round(D * levels[li - 1] / f), 0, nd - 1).astype(np.int64)
            iters = 1
        for _ in range(iters):
            C = mi_cost_from_table(Lf, Rf, mi_table(Lf, Rf, D), nd)
            if f == 1:
                return C
            D = sgm.select_disparity(sgm.aggregate(C, P1, P2, 8), subpixel=False).astype(np.int64)
    return C


# ---------------------------------------------------------------- D: MC-CNN


def mccnn_cost(left, right, ndisp, weights="dfc"):
    """Pretrained MC-CNN fast (CNES). weights: 'dfc' (satellite data, never saw Middlebury)
    or 'middlebury' (trained on most Middlebury 2014 scenes: only fair on unseen scenes)."""
    from mc_cnn.run import run_mc_cnn_fast
    from mc_cnn.weights import get_weights
    pad = lambda I: cv2.copyMakeBorder(sgm.to_gray(I), 5, 5, 5, 5, cv2.BORDER_REFLECT)
    path = str(get_weights(arch="fast", training_dataset=weights))
    # CNES convention: right x = left x + disp, disp in [-(ndisp-1), 0]; cost = -cosine similarity
    cv = run_mc_cnn_fast(pad(left), pad(right), -(ndisp - 1), 0, path)
    C = np.ascontiguousarray(cv[:, :, ::-1])  # index d now means left x matches right x - d
    C = np.nan_to_num(C, nan=1.0) + 1.0       # shift to [0, 2]; NaN (no match) = worst
    return _fill_left_border(C.astype(np.float32))
