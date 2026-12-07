"""Numerical helpers for simulation log analysis."""

import numpy as np


def estimate_speed(t, x, y):
    """Return planar speed in m/s, or None for insufficient/non-increasing times."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.ndim != 1 or x.shape != t.shape or y.shape != t.shape:
        raise ValueError("t, x and y must be one-dimensional arrays of equal length")
    if not all(np.isfinite(values).all() for values in (t, x, y)):
        raise ValueError("t, x and y must contain finite values")
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        return None
    return np.hypot(np.gradient(x, t), np.gradient(y, t))
