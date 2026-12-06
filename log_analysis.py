"""Numerical helpers for simulation log analysis."""

import numpy as np


def estimate_speed(t, x, y):
    """Return planar speed in m/s, or None for insufficient/non-increasing times."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        return None
    return np.hypot(np.gradient(x, t), np.gradient(y, t))
