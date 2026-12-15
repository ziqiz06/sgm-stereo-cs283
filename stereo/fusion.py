"""Candidate selection: several SGM runs propose a disparity per pixel ("friends"), and one
matching cost acts as the checker that picks among them, using its RAW score (before SGM
smoothing), so the checker's own SGM answer does not win automatically.

Per pair we compute and cache:
    D[k]        disparity of friend k (left image, sub-pixel)
    lr[k]       friend k passes the left-right consistency check (paper eq. 15)
    score[j,k]  raw cost of checker j at friend k's disparity (lower = better match)
Selection rules then run on the cache in milliseconds.
"""
import numpy as np

from . import costs, sgm

FRIENDS = ["A_sad", "B_census", "C_mi", "D_mccnn"]
SHORT = {"A_sad": "block matching", "B_census": "census", "C_mi": "mutual information", "D_mccnn": "MC-CNN"}


def raw_cost(name, left, right, ndisp, prm):
    p = prm[name]
    if name == "A_sad":
        return sgm.sad_cost_volume(left, right, ndisp, p["window"], p["mean_window"])
    if name == "B_census":
        return costs.census_cost(left, right, ndisp)
    if name == "C_mi":
        return costs.hmi_cost(left, right, ndisp, p["P1"], p["P2"])
    if name == "D_mccnn":
        return costs.mccnn_cost(left, right, ndisp, p.get("weights", "dfc"))
    raise KeyError(name)


def lr_consistent(DL, DR, tol=1.0):
    """Left pixel x with disparity d must land on a right pixel whose disparity agrees."""
    h, w = DL.shape
    xr = np.arange(w)[None, :] - np.round(DL).astype(int)
    inside = (xr >= 0) & (xr < w)
    ys = np.broadcast_to(np.arange(h)[:, None], (h, w))
    dr = np.full(DL.shape, np.inf, np.float32)
    dr[inside] = DR[ys[inside], xr[inside]]
    return inside & (np.abs(DL - dr) <= tol)


def candidates(pair, prm):
    """Run every friend (left and right SGM), the LR check, and every checker's scores."""
    L, R, nd = pair["left"], pair["right"], pair["ndisp"]
    K = len(FRIENDS)
    h, w = L.shape[:2]
    D = np.zeros((K, h, w), np.float32)
    lr = np.zeros((K, h, w), bool)
    raw = []
    for k, name in enumerate(FRIENDS):
        P1, P2 = prm[name]["P1"], prm[name]["P2"]
        C = raw_cost(name, L, R, nd, prm)
        D[k] = sgm.select_disparity(sgm.aggregate(C, P1, P2, 8))
        # right-image disparity: mirror both images so the right image becomes the base
        Cr = raw_cost(name, np.ascontiguousarray(R[:, ::-1]), np.ascontiguousarray(L[:, ::-1]), nd, prm)
        DR = sgm.select_disparity(sgm.aggregate(Cr, P1, P2, 8))[:, ::-1]
        lr[k] = lr_consistent(D[k], DR)
        raw.append(C.astype(np.float16))
        del Cr
    score = np.zeros((K, K, h, w), np.float32)
    yy, xx = np.indices((h, w))
    for k in range(K):
        di = np.clip(np.round(D[k]).astype(int), 0, nd - 1)
        for j in range(K):
            score[j, k] = raw[j][yy, xx, di]
    return dict(D=D, lr=lr, score=score)


# ---------------------------------------------------------------- selection rules


def pick(D, idx):
    return np.take_along_axis(D, idx[None], 0)[0]


def select_single(c, k):
    return c["D"][k]


def select_vote(c, lr_filter=False):
    """Median of the candidates (with lr_filter: median of those passing their LR check)."""
    D = c["D"].copy()
    if not lr_filter:
        return np.median(D, 0)
    Dm = np.where(c["lr"], D, np.nan)
    out = np.nanmedian(np.where(c["lr"].any(0)[None], Dm, D), 0)
    return out.astype(np.float32)


def select_checker(c, j, exclude_self=False, lr_filter=False):
    """Checker j picks the candidate with the lowest raw cost j.
    exclude_self: checker j may not choose friend j's own answer.
    lr_filter: only candidates passing their LR check; if none pass, all are allowed."""
    s = c["score"][j].copy()
    if exclude_self:
        s[j] = np.inf
    if lr_filter:
        allowed = c["lr"].copy()
        if exclude_self:
            allowed[j] = False
        any_ok = allowed.any(0)
        s = np.where(allowed | ~any_ok[None], s, np.inf)
    return pick(c["D"], np.argmin(s, 0))


def select_repair(c, base, j):
    """Keep friend `base` everywhere it passes its LR check. Where it fails, checker j picks among
    the OTHER friends' answers that do pass their LR check (if none pass, keep `base`).
    Returns (disparity, mask of changed pixels)."""
    out = c["D"][base].copy()
    s = np.where(c["lr"], c["score"][j], np.inf)
    s[base] = np.inf
    has = np.isfinite(s).any(0)
    alt = pick(c["D"], np.argmin(s, 0))
    m = ~c["lr"][base] & has
    out[m] = alt[m]
    return out, m


def select_oracle(c, gt):
    """Upper bound: the candidate closest to the ground truth (needs GT; not a real method)."""
    err = np.abs(c["D"] - np.nan_to_num(gt)[None])
    return pick(c["D"], np.argmin(err, 0))


def variants():
    """All selection rules, as (name, function(c, gt))."""
    v = [(f"single {SHORT[f]}", (lambda k: lambda c, gt: select_single(c, k))(k)) for k, f in enumerate(FRIENDS)]
    v += [("vote (median)", lambda c, gt: select_vote(c)),
          ("vote (median) + LR filter", lambda c, gt: select_vote(c, True))]
    for j, f in enumerate(FRIENDS):
        for ex in (False, True):
            for lrf in (False, True):
                name = f"checker {SHORT[f]}" + (" excl. self" if ex else "") + (" + LR filter" if lrf else "")
                v.append((name, (lambda j, ex, lrf: lambda c, gt: select_checker(c, j, ex, lrf))(j, ex, lrf)))
    for b, fb in enumerate(FRIENDS):
        for j, f in enumerate(FRIENDS):
            v.append((f"repair {SHORT[fb]} via checker {SHORT[f]}",
                      (lambda b, j: lambda c, gt: select_repair(c, b, j)[0])(b, j)))
    v.append(("perfect pick (upper bound)", select_oracle))
    return v
