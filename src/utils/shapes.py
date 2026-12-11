"""Closed contours classified by polygon approximation, and the refinement of round shapes
with the outline found by the circle and ellipse detectors.
"""

import math

import cv2
import numpy as np

from .common import _EPS, _get
from .overlaps import iou, nested_in


def _angle_at(p0, p1, p2):
    v1, v2 = p0 - p1, p2 - p1
    c = float(np.dot(v1, v2) / ((np.linalg.norm(v1) * np.linalg.norm(v2)) + _EPS))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))

_POLY_NAMES = {3: "triangle", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon"}

# Share of the rotated bounding box that the convex hull / the shape itself must fill
# for a shape to be called a rectangle.
_RECT_HULL_FILL = 0.88
_RECT_FILL = 0.80


def _classify(contour, tolerance=0.02):
    """Return (label, polygon) for a contour, or None when it is not a clean shape."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if area < 1 or perimeter < 1:
        return None
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / (hull_area + _EPS)
    # A rectangle: its convex hull is (almost) its rotated bounding box and the shape
    # fills most of that box. Text, a label or a notch inside a component, or a ragged
    # contour, must not turn it into an octagon or a heptagon: the corners of a
    # rotated rectangle are 90 degrees by construction, so the outline returned is
    # the clean box. A circle (0.785), an octagon (0.83) and a hexagon (0.75) fill
    # far less of their box, so they never pass.
    box = cv2.minAreaRect(hull)
    box_area = box[1][0] * box[1][1]
    if box_area > 1.0 and hull_area / box_area >= _RECT_HULL_FILL and area / box_area >= _RECT_FILL:
        corners = cv2.boxPoints(box).astype(np.float64)
        ratio = max(box[1]) / (min(box[1]) + _EPS)
        return ("square" if ratio < 1.12 else "rectangle"), corners
    poly = None
    for eps in (tolerance, 1.5 * tolerance, 2.25 * tolerance):
        poly = cv2.approxPolyDP(contour, eps * perimeter, True)
        if len(poly) <= 8:
            break
    vertices = len(poly)
    pts = poly.reshape(-1, 2).astype(np.float64)

    # A true polygon keeps its corner count when the tolerance is tight, a round
    # outline does not (it needs ever more vertices to follow the curve).
    hull_perimeter = cv2.arcLength(hull, True)
    tight = len(cv2.approxPolyDP(hull, 0.003 * hull_perimeter, True))
    if solidity > 0.9 and tight >= 9 and len(hull) >= 5:
        (_, _), (w, h), _ang = cv2.fitEllipse(hull)
        fit_area = math.pi * w * h / 4.0
        if abs(fit_area - hull_area) / (hull_area + _EPS) < 0.10:
            # Return the fitted outline itself so a round shape is drawn round,
            # not as the many-sided polygon used to classify it.
            (ecx, ecy), (ew, eh), eang = cv2.fitEllipse(hull)
            outline = cv2.ellipse2Poly((int(round(ecx)), int(round(ecy))),
                                       (max(1, int(round(ew / 2))), max(1, int(round(eh / 2)))),
                                       int(round(eang)), 0, 360, 5)
            return ("circle" if min(w, h) / max(w, h) > 0.9 else "ellipse"), \
                outline.reshape(-1, 2).astype(np.float64)
    if vertices == 4 and solidity > 0.85:
        angles = [_angle_at(pts[i - 1], pts[i], pts[(i + 1) % 4]) for i in range(4)]
        if all(70 <= a <= 110 for a in angles):
            (_, _), (w, h), _ang = cv2.minAreaRect(poly)
            ratio = max(w, h) / (min(w, h) + _EPS)
            return ("square" if ratio < 1.12 else "rectangle"), pts
        return "quadrilateral", pts
    if vertices in _POLY_NAMES and solidity > 0.85:
        # A regular polygon is convex; a zigzag outline that merely has that many
        # corners (leads of a component, a ragged contour) is not a polygon.
        if vertices >= 5 and not (cv2.isContourConvex(poly) and solidity > 0.9):
            return None
        return _POLY_NAMES[vertices], pts
    return None


def detect_shapes(ed, cfg=None):
    """Closed contours classified by polygon approximation.

    Returns a list of ``(label, polygon (N,2), bbox (x1,y1,x2,y2))``.
    """
    d = ed.dimension
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(ed.edges, cv2.MORPH_CLOSE, kernel)
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    # share of the image area, not of the shorter side squared
    min_area = _get(cfg, "min_area_pct", 0.1) / 100.0 * ed.width * ed.height
    tolerance = _get(cfg, "approx_tolerance_pct", 2.0) / 100.0
    max_shapes = int(_get(cfg, "max_shapes", 60))
    max_area = 0.95 * ed.width * ed.height
    candidates = []
    if hierarchy is None:
        return []
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        # Only hole contours (the interior of an outlined shape) are real shapes;
        # outer contours of filled blobs have no parent and no child.
        has_parent = hierarchy[0][i][3] != -1
        has_child = hierarchy[0][i][2] != -1
        if not has_parent and has_child:
            continue  # outer rim of an outline; its hole is used instead
        # Slivers (a stroke or an edge pair, not a shape) are too thin to be one.
        if min(cv2.minAreaRect(contour)[1]) < 0.02 * d:
            continue
        classified = _classify(contour, tolerance)
        if classified is None:
            continue
        label, polygon = classified
        # Verify the outline lies on real edges: the closing step above can join
        # unrelated edges into a closed loop, which is not an outline.
        if _outline_support(ed, contour) < _SHAPE_MIN_SUPPORT:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        candidates.append((area, label, polygon, (x, y, x + w, y + h)))
    candidates.sort(key=lambda c: -c[0])
    kept = []
    for area, label, polygon, box in candidates:
        # one object gives one shape: a box that (almost) repeats a kept one, or a
        # nested outline of the same kind that fills most of it, is the same object
        if any(iou(box, k[2]) > (0.6 if label == k[0] else 0.8) for k in kept):
            continue
        # a smaller outline of any kind inside a kept one that it nearly fills (the inner
        # edge of a sign's border, the face of a component) is the same object
        if any(nested_in(box, k[2]) for k in kept):
            continue
        # letters and symbols printed on a sign are marks on it, not shapes of their own
        # (a component on a board is: only round and many-sided parents count)
        if any(k[0] not in ("rectangle", "square", "quadrilateral")
               and nested_in(box, k[2], inside=0.95, fill=0.0)
               and (box[2] - box[0]) * (box[3] - box[1]) <= 0.15 * (k[2][2] - k[2][0]) * (k[2][3] - k[2][1])
               for k in kept):
            continue
        kept.append((label, polygon, box))
    return kept[:max_shapes]

# Share of a shape's outline that must lie on edge pixels.
_SHAPE_MIN_SUPPORT = 0.7


def _outline_support(ed, contour):
    """Share of the contour that lies on real edge pixels."""
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(points) > 600:
        points = points[np.linspace(0, len(points) - 1, 600).astype(int)]
    dist, _ = ed.nearest()
    xs = np.clip(np.rint(points[:, 0]).astype(int), 0, ed.width - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(int), 0, ed.height - 1)
    on_edge = dist[ys, xs] <= max(2.0, 0.004 * ed.dimension)
    return float(on_edge.mean())


def refine_round_shapes(shapes, circles, ellipses):
    """Give round shapes the outline found by the circle / ellipse detectors.

    A shape is called round by ``_classify``; its outline is then taken from the
    best matching result of ``detect_circles`` / ``detect_ellipses`` (the same
    functions the Circle and Ellipse executors use) when one overlaps it.
    """
    circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3)
    refined = []
    for label, polygon, box in shapes:
        if label not in ("circle", "ellipse"):
            refined.append((label, polygon, box))
            continue
        best, outline = 0.3, None
        for cx, cy, r in circles:
            overlap = iou(box, (cx - r, cy - r, cx + r, cy + r))
            if overlap > best:
                best = overlap
                outline = cv2.ellipse2Poly((int(round(cx)), int(round(cy))),
                                           (max(1, int(round(r))), max(1, int(round(r)))),
                                           0, 0, 360, 5)
        for ellipse in ellipses:
            (cx, cy), (w, h), angle = ellipse
            corners = cv2.boxPoints(ellipse)
            overlap = iou(box, (corners[:, 0].min(), corners[:, 1].min(),
                                 corners[:, 0].max(), corners[:, 1].max()))
            if overlap > best:
                best = overlap
                outline = cv2.ellipse2Poly((int(round(cx)), int(round(cy))),
                                           (max(1, int(round(w / 2))), max(1, int(round(h / 2)))),
                                           int(round(angle)), 0, 360, 5)
        if outline is not None:
            polygon = outline.reshape(-1, 2).astype(np.float64)
        refined.append((label, polygon, box))
    return refined