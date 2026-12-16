"""How many test clips also appear, exactly, in the training set (mirrors included)?"""
import sys
import numpy as np
from data import flip_h, flip_v, load

for bench in sys.argv[2:] or ["iccad2", "iccad3"]:
    x, y = load(sys.argv[1], bench, "train")
    xt, yt = load(sys.argv[1], bench, "test")
    key = lambda a: [r.tobytes() for r in np.asarray(a).round().astype(np.int16)]
    seen, mirrored = set(key(x)), set(key(x)) | set(key(flip_h(x))) | set(key(flip_v(x))) | set(key(flip_h(flip_v(x))))
    same = np.array([k in seen for k in key(xt)])
    mir = np.array([k in mirrored for k in key(xt)])
    for c, n in ((1, "hotspots"), (0, "normal")):
        print(f"{bench} {n}: {same[yt == c].mean():.1%} exact copies, {mir[yt == c].mean():.1%} with mirrors, of {(yt == c).sum()}")
