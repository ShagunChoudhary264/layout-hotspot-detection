import numpy as np


def rates(score, y, threshold):
    """Recall on hotspots, and false-alarm rate on normal clips."""
    hit = score >= threshold
    return hit[y == 1].mean(), hit[y == 0].mean()


def pick_threshold(score, y):
    """Threshold with the largest (recall - false-alarm rate). Use on validation data only."""
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    tpr, fpr = np.cumsum(t) / t.sum(), np.cumsum(1 - t) / (1 - t).sum()
    last = np.append(s[1:] != s[:-1], True)  # only cut between different scores
    best = np.argmax(np.where(last, tpr - fpr, -1))
    nxt = s[best + 1] if best + 1 < len(s) else s[best] - 1
    return (s[best] + nxt) / 2
