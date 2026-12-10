"""Rules baseline using loudness and the count of distinct transients."""
from itertools import product
import numpy as np

from backend.config import SAMPLE_RATE


def envelope(window):
    frames = window.reshape(-1, SAMPLE_RATE // 50)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def rules(levels, loudness, relative_peak, knock_limit):
    peak = levels.max()
    if peak < loudness:
        return 0
    active = levels >= peak * relative_peak
    onsets = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    count = int(bool(len(onsets))) + int(np.sum(np.diff(onsets) >= 4))
    if count == 0:
        return 0
    return 1 if count <= knock_limit else 2


def tune(windows, labels, score):
    envelopes = [envelope(window) for window in windows]
    grid = product((0.003, 0.008, 0.015, 0.025, 0.04, 0.07, 0.12),
                   (0.22, 0.35, 0.50, 0.65), (1, 2, 3, 4, 5))
    return max(grid, key=lambda params: score(labels, [rules(level, *params) for level in envelopes]))
