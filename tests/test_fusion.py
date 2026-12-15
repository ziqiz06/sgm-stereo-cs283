"""Checks for stereo/fusion.py and stereo/costs.py. Run: .venv/bin/python tests/test_fusion.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stereo import costs, fusion, sgm  # noqa: E402


def shifted_pair(shift=5, h=40, w=90, seed=1):
    rng = np.random.default_rng(seed)
    right = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    left = np.roll(right, shift, axis=1)  # left(x) = right(x - shift)
    return left, right


def test_mirror_gives_right_disparity_and_lr_passes():
    L, R = shifted_pair()
    C = sgm.sad_cost_volume(L, R, 16, 3)
    DL = sgm.select_disparity(sgm.aggregate(C, 4, 64, 8), False)
    Cr = sgm.sad_cost_volume(np.ascontiguousarray(R[:, ::-1]), np.ascontiguousarray(L[:, ::-1]), 16, 3)
    DR = sgm.select_disparity(sgm.aggregate(Cr, 4, 64, 8), False)[:, ::-1]
    assert np.all(DL[5:-5, 10:-5] == 5) and np.all(DR[5:-5, 5:-10] == 5)
    ok = fusion.lr_consistent(DL, DR)
    assert ok[5:-5, 10:-5].all()


def test_lr_flags_disagreement():
    DL = np.full((3, 10), 2.0, np.float32)
    DR = np.full((3, 10), 2.0, np.float32)
    DR[:, 3] = 6.0  # left x=5 (d=2) lands on right x=3, which disagrees
    ok = fusion.lr_consistent(DL, DR)
    assert not ok[0, 5] and ok[0, 6] and not ok[0, 0]  # x=0 lands outside the right image


def test_census_recovers_shift():
    L, R = shifted_pair()
    C = costs.census_cost(L, R, 16)
    d = sgm.select_disparity(sgm.aggregate(C, 2, 20, 8), False)
    assert np.all(d[5:-5, 12:-5] == 5)


def test_checker_rules():
    D = np.array([1.0, 5.0, 9.0], np.float32)[:, None, None]          # 3 candidates, 1 pixel
    score = np.zeros((3, 3, 1, 1), np.float32)
    score[0, :, 0, 0] = [0.1, 0.5, 0.9]   # checker 0 prefers its own candidate 0
    score[1, :, 0, 0] = [0.7, 0.2, 0.3]
    lr = np.array([True, False, True])[:, None, None]
    c = dict(D=D, lr=lr, score=score)
    assert fusion.select_checker(c, 0)[0, 0] == 1.0
    assert fusion.select_checker(c, 0, exclude_self=True)[0, 0] == 5.0
    assert fusion.select_checker(c, 0, exclude_self=True, lr_filter=True)[0, 0] == 9.0
    assert fusion.select_checker(c, 1, lr_filter=True)[0, 0] == 9.0
    c["lr"] = np.zeros_like(lr)  # nobody passes: fall back to all candidates
    assert fusion.select_checker(c, 1, lr_filter=True)[0, 0] == 5.0
    assert fusion.select_oracle(c, np.array([[8.0]]))[0, 0] == 9.0


if __name__ == "__main__":
    test_mirror_gives_right_disparity_and_lr_passes()
    test_lr_flags_disagreement()
    test_census_recovers_shift()
    test_checker_rules()
    print("all fusion tests passed")
