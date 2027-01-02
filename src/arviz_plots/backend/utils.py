"""Utilities shared by plotting backends."""

import numpy as np
from numpy.typing import ArrayLike


def color_limits(
    values: ArrayLike, vmin: float | None = None, vmax: float | None = None
) -> tuple[float, float]:
    """Return finite color limits, including for constant or nonfinite values."""
    finite_values = np.asarray(values)[np.isfinite(values)]
    low = (
        (float(np.min(finite_values)) if finite_values.size else 0.0)
        if vmin is None
        else float(vmin)
    )
    high = (
        (float(np.max(finite_values)) if finite_values.size else 1.0)
        if vmax is None
        else float(vmax)
    )
    if low == high:
        high = low + 1
    return low, high


def interpolate_segments(theta, r, max_step=np.pi / 90):
    """Subdivide polar line segments to render smooth curves."""
    theta = np.atleast_1d(theta)
    r = np.broadcast_to(r, theta.shape)

    if theta.size < 2:
        return theta, r

    steps = np.ceil(np.abs(np.diff(theta)) / max_step)
    steps = np.where(np.isfinite(steps), steps.clip(min=1), 1).astype(int)

    t = np.concatenate([np.linspace(i, i + 1, n, endpoint=False) for i, n in enumerate(steps)])
    t = np.append(t, theta.size - 1)

    nodes = np.arange(theta.size)
    return np.interp(t, nodes, theta), np.interp(t, nodes, r)


def polar_to_cartesian(theta, r):
    """Convert angles in radians and radii to cartesian coordinates."""
    theta = np.asarray(theta)
    r = np.asarray(r)
    return r * np.cos(theta), r * np.sin(theta)


def step_vertices(x, y):
    """Return the vertices of a step line where each value holds until the next x."""
    x = np.atleast_1d(x)
    y = np.atleast_1d(y)
    return np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]
