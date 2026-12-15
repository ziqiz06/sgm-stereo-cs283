"""Semi-Global Matching (Hirschmuller, PAMI 2008), core steps:

    1. matching cost  C[y, x, d]     block SAD (mean absolute difference over a window)
    2. aggregation    S = sum_r L_r  eq. (13)-(14), 1/2/4/8 path directions
    3. disparity      argmin_d S     winner-takes-all (Sec. 2.3)
    4. sub-pixel      parabola fit through S[d-1], S[d], S[d+1]

Convention: left image is the base image, a left pixel (y, x) at disparity d matches
right pixel (y, x - d). Disparities searched: 0 .. ndisp-1.
"""
import cv2
import numpy as np
from numba import njit, prange

# ---------------------------------------------------------------- 1. matching cost


def to_gray(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def remove_local_mean(img, k):
    """I - mean of I over a k x k window: cancels brightness offsets between the two cameras."""
    return img - cv2.blur(img, (k, k), borderType=cv2.BORDER_REFLECT)


def sad_cost_volume(left, right, ndisp, window=5, mean_window=0):
    """C[y, x, d] = mean |I_L(y', x') - I_R(y', x' - d)| over a window x window block.

    Using the *mean* (not the sum) keeps costs in intensity units (0..255) whatever the
    window size, so P1/P2 do not need rescaling when the window changes.
    window=1 gives the pixelwise absolute difference.
    mean_window > 0 first subtracts each image's local mean (an approximate zero-mean SAD),
    which makes the cost tolerant to brightness/exposure differences between the cameras.
    Where x - d falls outside the right image there is no match; we copy the cost of the
    largest valid disparity so those columns stay neutral instead of pulling the result.
    """
    L, R = to_gray(left), to_gray(right)
    if mean_window:
        L, R = remove_local_mean(L, mean_window), remove_local_mean(R, mean_window)
    h, w = L.shape
    C = np.empty((h, w, ndisp), np.float32)
    for d in range(ndisp):
        diff = np.empty((h, w), np.float32)
        diff[:, d:] = np.abs(L[:, d:] - R[:, : w - d]) if d > 0 else np.abs(L - R)
        if d > 0:
            diff[:, :d] = diff[:, d:d + 1]  # placeholder (edge copy, so the blur isn't polluted); overwritten below
        if window > 1:
            diff = cv2.blur(diff, (window, window), borderType=cv2.BORDER_REFLECT)
        C[:, :, d] = diff
    # pixels x < d: replace with cost at the largest valid disparity (d = x)
    for x in range(min(ndisp - 1, w)):
        C[:, x, x + 1:] = C[:, x, x : x + 1]
    return C


# ---------------------------------------------------------------- 2. aggregation

# path directions r = (dy, dx); the path arrives at p from p - r
DIRECTIONS = {
    1: [(0, 1)],                                           # left -> right only
    2: [(0, 1), (0, -1)],                                  # both horizontal
    4: [(0, 1), (0, -1), (1, 0), (-1, 0)],                 # + vertical
    8: [(0, 1), (0, -1), (1, 0), (-1, 0),
        (1, 1), (1, -1), (-1, 1), (-1, -1)],               # + diagonals
}


@njit(inline="always")
def _step(Cp, Lprev, Lout, P1, P2):
    """Eq. (13): L(p,d) = C(p,d) + min(L(p-r,d), L(p-r,d±1)+P1, min_i L(p-r,i)+P2) - min_k L(p-r,k)."""
    D = Cp.shape[0]
    m = Lprev[0]
    for d in range(1, D):
        if Lprev[d] < m:
            m = Lprev[d]
    jump = m + P2
    for d in range(D):
        best = Lprev[d]
        if d > 0 and Lprev[d - 1] + P1 < best:
            best = Lprev[d - 1] + P1
        if d < D - 1 and Lprev[d + 1] + P1 < best:
            best = Lprev[d + 1] + P1
        if jump < best:
            best = jump
        Lout[d] = Cp[d] + best - m


@njit(inline="always")
def _p2(P1, P2, adaptive, Ia, Ib):
    if not adaptive:
        return P2
    g = abs(Ia - Ib)
    v = P2 / g if g > 1.0 else P2
    return v if v > P1 else P1


@njit(parallel=True, cache=True)
def _aggregate_horizontal(C, S, gray, dx, P1, P2, adaptive):
    """Paths along rows: rows are independent -> parallel over y."""
    H, W, D = C.shape
    for y in prange(H):
        prev = np.empty(D, np.float32)
        cur = np.empty(D, np.float32)
        x0 = 0 if dx > 0 else W - 1
        for d in range(D):
            prev[d] = C[y, x0, d]
            S[y, x0, d] += prev[d]
        for k in range(1, W):
            x = x0 + k * dx
            p2 = _p2(P1, P2, adaptive, gray[y, x], gray[y, x - dx])
            _step(C[y, x], prev, cur, P1, p2)
            for d in range(D):
                S[y, x, d] += cur[d]
            prev, cur = cur, prev


@njit(parallel=True, cache=True)
def _aggregate_vertical_or_diag(C, S, gray, dy, dx, P1, P2, adaptive):
    """Paths with dy != 0: row by row, each row parallel over x using the previous row."""
    H, W, D = C.shape
    prev_row = np.empty((W, D), np.float32)
    cur_row = np.empty((W, D), np.float32)
    y0 = 0 if dy > 0 else H - 1
    for x in prange(W):
        for d in range(D):
            prev_row[x, d] = C[y0, x, d]
            S[y0, x, d] += prev_row[x, d]
    for k in range(1, H):
        y = y0 + k * dy
        for x in prange(W):
            xs = x - dx
            if xs < 0 or xs >= W:   # path starts here (enters at the image border)
                for d in range(D):
                    cur_row[x, d] = C[y, x, d]
            else:
                p2 = _p2(P1, P2, adaptive, gray[y, x], gray[y - dy, xs])
                _step(C[y, x], prev_row[xs], cur_row[x], P1, p2)
            for d in range(D):
                S[y, x, d] += cur_row[x, d]
        prev_row, cur_row = cur_row, prev_row


def aggregate(C, P1, P2, paths=8, gray=None, adaptive_p2=False):
    """S[y, x, d] = sum over path directions r of L_r(p, d)  (eq. 14)."""
    C = np.ascontiguousarray(C, dtype=np.float32)
    S = np.zeros_like(C)
    if gray is None:
        gray = np.zeros(C.shape[:2], np.float32)
    dirs = DIRECTIONS[paths] if isinstance(paths, int) else paths
    for dy, dx in dirs:
        if dy == 0:
            _aggregate_horizontal(C, S, gray, dx, float(P1), float(P2), adaptive_p2)
        else:
            _aggregate_vertical_or_diag(C, S, gray, dy, dx, float(P1), float(P2), adaptive_p2)
    return S


# ---------------------------------------------------------------- 3-4. disparity selection


def select_disparity(S, subpixel=True):
    """Winner-takes-all over d, optionally refined by fitting a parabola (Sec. 2.3)."""
    D = S.shape[2]
    d = np.argmin(S, axis=2)
    disp = d.astype(np.float32)
    if subpixel:
        inner = (d > 0) & (d < D - 1)
        dc = np.clip(d, 1, D - 2)
        y, x = np.indices(d.shape)
        s0 = S[y, x, dc - 1]
        s1 = S[y, x, dc]
        s2 = S[y, x, dc + 1]
        denom = s0 - 2 * s1 + s2
        ok = inner & (denom > 1e-6)
        offset = np.zeros_like(disp)
        offset[ok] = (s0[ok] - s2[ok]) / (2 * denom[ok])
        disp += np.clip(offset, -0.5, 0.5)
    return disp


# ---------------------------------------------------------------- full pipelines

DEFAULTS = dict(window=5, mean_window=0, P1=4.0, P2=64.0, paths=8, subpixel=True, adaptive_p2=False)


def block_matching(pair, window=7, mean_window=0, subpixel=True):
    """Our plain block matcher: WTA directly on the SAD cost (no aggregation)."""
    C = sad_cost_volume(pair["left"], pair["right"], pair["ndisp"], window, mean_window)
    return select_disparity(C, subpixel)


def sgm(pair, **params):
    """Core SGM on a pair dict. Returns dense float32 disparity (no invalid pixels).
    Keyword params override DEFAULTS: window, mean_window, P1, P2, paths, subpixel, adaptive_p2."""
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown SGM parameters: {unknown}")
    o = {**DEFAULTS, **{k: v for k, v in params.items() if v is not None}}
    C = sad_cost_volume(pair["left"], pair["right"], pair["ndisp"], o["window"], o["mean_window"])
    S = aggregate(C, o["P1"], o["P2"], o["paths"], to_gray(pair["left"]), o["adaptive_p2"])
    return select_disparity(S, o["subpixel"])
