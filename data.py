"""Load the ICCAD 2012 feature tensors and mirror them for augmentation."""
import os
import numpy as np

CHANNELS, GRID = 32, 12  # 32 DCT values for each of 12 x 12 blocks in a clip


def zigzag(count):
    """(vertical, horizontal) DCT frequency of each channel, in JPEG zigzag order."""
    order, s = [], 0
    while len(order) < count:
        diagonal = [(i, s - i) for i in range(s + 1)]
        order += diagonal[::-1] if s % 2 == 0 else diagonal
        s += 1
    return np.array(order[:count])


FREQ = zigzag(CHANNELS)
# Mirroring a block only changes the sign of its odd DCT frequencies.
SIGN_V = (1 - 2 * (FREQ[:, 0] % 2)).astype(np.float32)
SIGN_H = (1 - 2 * (FREQ[:, 1] % 2)).astype(np.float32)


def flip_h(x):
    """Left-right mirror of clips, done directly on the DCT features."""
    return x[..., ::-1] * SIGN_H[:, None, None]


def flip_v(x):
    """Up-down mirror of clips, done directly on the DCT features."""
    return x[..., ::-1, :] * SIGN_V[:, None, None]


def load(root, name, split):
    """Returns features (n, 32, 12, 12) and labels (n,), 1 = hotspot. Caches the slow CSV read."""
    cache = os.path.join(root, f"{name}_{split}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["x"].astype(np.float32), d["y"]
    import pandas as pd
    folder = os.path.join(root, name, split)
    files = ["dc"] + [f"ac{i}" for i in range(1, CHANNELS)]
    x = np.stack([pd.read_csv(f"{folder}/{f}.csv", header=None, dtype=np.float32).values for f in files], 1)
    x = x.reshape(-1, CHANNELS, GRID, GRID)
    y = np.loadtxt(f"{folder}/label.csv").astype(np.int64)
    if len(x) != len(y):
        raise ValueError(f"{folder}: {len(x)} clips but {len(y)} labels")
    np.savez(cache, x=x.astype(np.int16), y=y)
    return x, y


def split_train_val(y, fraction, seed):
    """Stratified split: both parts keep the same share of hotspots."""
    rng = np.random.default_rng(seed)
    val = np.concatenate([rng.permutation(np.flatnonzero(y == c))[: int(round(fraction * (y == c).sum()))] for c in (0, 1)])
    mask = np.zeros(len(y), bool)
    mask[val] = True
    return np.flatnonzero(~mask), np.flatnonzero(mask)
