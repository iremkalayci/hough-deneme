"""Small helpers every detector uses (``_EPS``, ``_get``) and the circle and curve geometry
shared by the circle, ellipse, dashed-line and shape detectors: Kasa circle fit, refit on the
radially aligned edge pixels, duplicate test, edge support of sampled curves.
"""

import math

import numpy as np


_EPS = 1e-9


def _get(cfg, key, default):
    value = None if cfg is None else cfg.get(key)
    return default if value is None else value


def _supported_samples(ed, sx, sy, normal_x, normal_y, tol=1.6, min_cos=0.82):
    """Which curve samples lie on an edge whose gradient is perpendicular to the curve.

    Returns ``(inside, supported)`` boolean arrays.
    """
    dist, labels = ed.nearest()
    # a degenerate fit can leave NaN or infinite samples; they are simply not on any edge
    finite = np.isfinite(sx) & np.isfinite(sy)
    px = np.rint(np.where(finite, sx, -1.0)).astype(np.int64)
    py = np.rint(np.where(finite, sy, -1.0)).astype(np.int64)
    inside = finite & (px >= 0) & (px < ed.width) & (py >= 0) & (py < ed.height)
    supported = np.zeros(len(sx), dtype=bool)
    if not inside.any() or ed.count == 0:
        return inside, supported
    ix, iy = px[inside], py[inside]
    near = dist[iy, ix] <= tol
    index = labels[iy, ix] - 1
    index = np.clip(index, 0, ed.count - 1)
    cos_angle = np.abs(ed.ux[index] * normal_x[inside] + ed.uy[index] * normal_y[inside])
    supported[inside] = near & (cos_angle >= min_cos)
    return inside, supported


def _angular_coverage(angles, bins=72):
    """Fraction of ``bins`` angular sectors that contain at least one angle."""
    if len(angles) == 0:
        return 0.0
    hist = np.zeros(bins, dtype=bool)
    idx = (np.mod(angles, 2 * math.pi) / (2 * math.pi) * bins).astype(int) % bins
    hist[idx] = True
    return float(hist.mean())


def _fit_circle(x, y):
    """Algebraic (Kasa) least-squares circle through points; returns (cx, cy, r) or None."""
    if len(x) < 3:
        return None
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    a = np.column_stack((u, v, np.ones_like(u)))
    b = -(u * u + v * v)
    try:
        solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx = -solution[0] / 2.0
    cy = -solution[1] / 2.0
    radicand = cx * cx + cy * cy - solution[2]
    if radicand <= 0 or not np.isfinite(radicand):
        return None
    return cx + mx, cy + my, math.sqrt(radicand)


def _circle_through(p1, p2, p3):
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-6:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay)
          + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx)
          + (cx * cx + cy * cy) * (bx - ax)) / d
    return ux, uy, math.hypot(ax - ux, ay - uy)


def _duplicate_circle(a, b):
    big = max(a[2], b[2])
    return math.hypot(a[0] - b[0], a[1] - b[1]) < 0.3 * big and abs(a[2] - b[2]) < 0.3 * big


def _refine_circle(ed, cx, cy, r, tolerance_scale=1.0):
    """Iteratively refit a circle to the radially-aligned edge pixels around it."""
    for step in range(3):
        tol = max(1.6, 0.05 * r * tolerance_scale / (1 + step))
        margin = r + tol
        near = (np.abs(ed.xs - cx) <= margin) & (np.abs(ed.ys - cy) <= margin)
        if near.sum() < 8:
            return None
        x, y, ux, uy = ed.xs[near], ed.ys[near], ed.ux[near], ed.uy[near]
        dx, dy = x - cx, y - cy
        dist = np.hypot(dx, dy) + _EPS
        radial = np.abs(ux * dx / dist + uy * dy / dist)
        inliers = (np.abs(dist - r) <= tol) & (radial >= 0.82)
        if inliers.sum() < 8:
            return None
        fit = _fit_circle(x[inliers], y[inliers])
        if fit is None:
            return None
        cx, cy, r = fit
        if r <= 2:
            return None
    return cx, cy, r