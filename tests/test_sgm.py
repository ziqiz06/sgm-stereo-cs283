"""Correctness checks for stereo/sgm.py. Run: .venv/bin/python -m pytest tests -q
(or just .venv/bin/python tests/test_sgm.py)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stereo.sgm import DIRECTIONS, aggregate, sad_cost_volume, select_disparity  # noqa: E402


def reference_path(C, dy, dx, P1, P2):
    """Slow, literal implementation of eq. (13) for one direction."""
    H, W, D = C.shape
    L = np.zeros_like(C, dtype=np.float64)
    ys = range(H) if dy >= 0 else range(H - 1, -1, -1)
    xs = list(range(W)) if dx >= 0 else list(range(W - 1, -1, -1))
    for y in ys:
        for x in xs:
            py, px = y - dy, x - dx
            if not (0 <= py < H and 0 <= px < W):
                L[y, x] = C[y, x]
                continue
            prev = L[py, px]
            m = prev.min()
            for d in range(D):
                cands = [prev[d], m + P2]
                if d > 0:
                    cands.append(prev[d - 1] + P1)
                if d < D - 1:
                    cands.append(prev[d + 1] + P1)
                L[y, x, d] = C[y, x, d] + min(cands) - m
    return L


def test_aggregation_matches_reference():
    rng = np.random.default_rng(0)
    C = rng.uniform(0, 50, size=(7, 9, 6)).astype(np.float32)
    for dy, dx in DIRECTIONS[8]:
        ours = aggregate(C, 3.0, 20.0, paths=[(dy, dx)])
        ref = reference_path(C, dy, dx, 3.0, 20.0)
        assert np.allclose(ours, ref, atol=1e-3), (dy, dx)
    S8 = aggregate(C, 3.0, 20.0, paths=8)
    ref8 = sum(reference_path(C, dy, dx, 3.0, 20.0) for dy, dx in DIRECTIONS[8])
    assert np.allclose(S8, ref8, atol=1e-2)


def test_recovers_constant_shift():
    """A random-texture image shifted by 5 px must give disparity 5 (away from the border)."""
    rng = np.random.default_rng(1)
    right = rng.integers(0, 256, size=(40, 80, 3), dtype=np.uint8)
    left = np.roll(right, 5, axis=1)  # left(x) = right(x - 5)
    C = sad_cost_volume(left, right, 16, window=3)
    S = aggregate(C, 4, 64, paths=8)
    assert np.all(select_disparity(S, subpixel=False)[5:-5, 10:-5] == 5)
    # the parabola fit is only an approximation for SAD (V-shaped) costs -> small bias
    assert np.allclose(select_disparity(S, subpixel=True)[5:-5, 10:-5], 5, atol=0.25)


def test_subpixel_parabola():
    S = np.array([[[10.0, 4.0, 6.0, 20.0]]], np.float32)  # minimum between 1 and 2
    d = select_disparity(S, subpixel=True)[0, 0]
    assert 1.0 < d < 1.5
    assert select_disparity(S, subpixel=False)[0, 0] == 1


if __name__ == "__main__":
    test_aggregation_matches_reference()
    test_recovers_constant_shift()
    test_subpixel_parabola()
    print("all SGM tests passed")
