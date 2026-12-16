import os, sys
import numpy as np
from scipy.fft import dctn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import CHANNELS, FREQ, GRID, flip_h, flip_v, split_train_val
from metrics import pick_threshold, rates


def features(img):
    n = img.shape[0] // GRID
    out = np.zeros((CHANNELS, GRID, GRID), np.float32)
    for r in range(GRID):
        for c in range(GRID):
            d = dctn(img[r * n:(r + 1) * n, c * n:(c + 1) * n], norm="ortho")
            out[:, r, c] = d[FREQ[:, 0], FREQ[:, 1]]
    return out


def test_mirror_matches_mirrored_image():
    img = np.random.default_rng(0).random((240, 240))
    assert np.allclose(flip_h(features(img)), features(img[:, ::-1]), atol=1e-4)
    assert np.allclose(flip_v(features(img)), features(img[::-1]), atol=1e-4)


def test_threshold_and_rates():
    s, y = np.array([0.9, 0.8, 0.7, 0.2, 0.1]), np.array([1, 1, 0, 0, 0])
    assert rates(s, y, pick_threshold(s, y)) == (1.0, 0.0)


def test_split_is_disjoint_and_stratified():
    y = np.array([1] * 20 + [0] * 180)
    tr, va = split_train_val(y, 0.2, 0)
    assert not set(tr) & set(va) and len(tr) + len(va) == 200 and y[va].sum() == 4
