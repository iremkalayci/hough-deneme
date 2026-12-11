"""Which detection explains which: lines that are only chords or rim pieces of a circle,
circle candidates that are only straight lines, circles that duplicate another. Used to
remove double detections between the detectors.
"""

import math

import cv2
import numpy as np

from .common import _EPS, _duplicate_circle
from .edges import _stroke_width


def nested_in(inner, outer, inside=0.9, fill=0.45):
    """True when box ``inner`` lies (almost) inside ``outer`` and fills much of it."""
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    big = (outer[2] - outer[0]) * (outer[3] - outer[1])
    return area > 0 and ix * iy >= inside * area and area >= fill * big


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + _EPS)


def drop_lines_on_circles(lines, circles, tolerance=3.5):
    """Remove straight pieces that are only chords of a detected circle rim."""
    lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
    circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3)
    if not len(lines) or not len(circles):
        return lines
    keep = np.ones(len(lines), dtype=bool)
    for cx, cy, r in circles:
        tol = max(tolerance, 0.08 * r)
        ends = np.stack(
            (np.hypot(lines[:, 0] - cx, lines[:, 1] - cy),
             np.hypot(lines[:, 2] - cx, lines[:, 3] - cy)))
        chord = np.all(np.abs(ends - r) <= tol, axis=0)
        # a line shorter than the diameter that hugs the rim is a rim artefact
        length = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
        keep &= ~(chord & (length <= 2.05 * r))
    return lines[keep]


def drop_lines_on_rims(ed, lines, circles, max_fraction=0.5):
    """Remove line pieces whose edge pixels mostly lie on a circle rim.

    A chord of a thick ring does not touch the rim at both ends, so the
    end-point test of drop_lines_on_circles misses it. A real line only
    crosses a rim, so a small share of its edge pixels lies on one.
    """
    lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
    circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3)
    if not len(lines) or not len(circles) or ed.count == 0:
        return lines
    band = max(4.0, 0.6 * _stroke_width(ed))
    rim = np.min([np.abs(np.hypot(ed.xs - cx, ed.ys - cy) - r) for cx, cy, r in circles], axis=0)
    keep = np.ones(len(lines), dtype=bool)
    for i, (x1, y1, x2, y2) in enumerate(lines):
        length = math.hypot(x2 - x1, y2 - y1) + _EPS
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        along = (ed.xs - x1) * ux + (ed.ys - y1) * uy
        across = -(ed.xs - x1) * uy + (ed.ys - y1) * ux
        near = (along >= 0) & (along <= length) & (np.abs(across) <= band / 0.6 / 2 + 4.0)
        if int(near.sum()) >= 10 and float((rim[near] <= max(6.0, band)).mean()) > max_fraction:
            keep[i] = False
    return lines[keep]


def drop_circles_on_lines(ed, circles, lines, max_fraction=0.35):
    """Remove circle candidates whose edge support is mostly explained by straight lines."""
    circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3)
    lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
    if not len(circles) or not len(lines) or ed.count == 0:
        return circles
    xs_i, ys_i = ed.xs.astype(int), ed.ys.astype(int)
    # An edge pixel only counts as "on a line" when its gradient is perpendicular
    # to that line; a line that merely crosses a rim does not explain the rim.
    on_line = np.zeros(ed.count, dtype=bool)
    for x1, y1, x2, y2 in lines:
        mask = np.zeros((ed.height, ed.width), dtype=np.uint8)
        cv2.line(mask, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 255, 5)
        length = math.hypot(x2 - x1, y2 - y1) + _EPS
        nx, ny = -(y2 - y1) / length, (x2 - x1) / length
        on_line |= (mask[ys_i, xs_i] > 0) & (np.abs(ed.ux * nx + ed.uy * ny) >= 0.9)
    keep = []
    for cx, cy, r in circles:
        dx, dy = ed.xs - cx, ed.ys - cy
        dist = np.hypot(dx, dy) + _EPS
        owned = (np.abs(dist - r) <= 2.5) & (np.abs(ed.ux * dx / dist + ed.uy * dy / dist) >= 0.9)
        total = int(owned.sum())
        keep.append(total == 0 or float((owned & on_line).sum()) / total <= max_fraction)
    return circles[np.asarray(keep, dtype=bool)]


def merge_circles(primary, extra):
    """Append ``extra`` circles that do not duplicate any ``primary`` circle."""
    primary = np.asarray(primary, dtype=np.float64).reshape(-1, 3)
    extra = np.asarray(extra, dtype=np.float64).reshape(-1, 3)
    kept = [tuple(c) for c in primary]
    for c in extra:
        if not any(_duplicate_circle(tuple(c), k) for k in kept):
            kept.append(tuple(c))
    return np.asarray(kept, dtype=np.float64).reshape(-1, 3)