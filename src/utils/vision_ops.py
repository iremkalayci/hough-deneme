"""SDK-independent detection engines for the Hough Transform capsule.

Every executor in the capsule is a thin wrapper around one function here, so
the algorithms can be tested without the NovaVision runtime.

Shared design
-------------
* ``prepare_edges`` turns a grayscale frame into an ``EdgeData`` bundle:
  noise-aware denoising, local-contrast equalisation, and Canny thresholds
  derived from the image itself (no fixed 50/150).
* Candidates come from a Hough accumulator (lines, circles) or from edge
  fragments (ellipses, partial arcs). Every candidate is then *verified*
  against the edge map with a gradient-orientation test and least-squares
  refined, because accumulator peaks alone are what create false detections.
* Nothing here has user-tunable parameters. All sizes scale with the shorter
  image side ``D`` so one setting works for small and large frames.
"""

import math

import cv2
import numpy as np


_EPS = 1e-9


def _get(cfg, key, default):
    value = None if cfg is None else cfg.get(key)
    return default if value is None else value
_COS = math.cos


# ---------------------------------------------------------------------------
# Segment merging
# ---------------------------------------------------------------------------

_PAIR_BLOCK_SIZE = 256
_MAX_MERGE_SEGMENTS = 4000


def _as_segments(segments):
    values = np.asarray(segments)
    if values.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    try:
        values = values.reshape(-1, 4).astype(np.float64, copy=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Segments must be an array with four coordinates each.") from error
    if not np.all(np.isfinite(values)):
        raise ValueError("Segment coordinates must be finite.")
    return values


def _canonicalize(segments):
    values = _as_segments(segments)
    if not len(values):
        return values, np.empty((0,), dtype=np.int64)
    reverse = (values[:, 0] > values[:, 2]) | (
        (values[:, 0] == values[:, 2]) & (values[:, 1] > values[:, 3])
    )
    result = values.copy()
    result[reverse, :2] = values[reverse, 2:4]
    result[reverse, 2:4] = values[reverse, :2]
    order = np.lexsort((result[:, 3], result[:, 2], result[:, 1], result[:, 0]))
    return result[order], order


def _ordered_int_segments(segments):
    if not segments:
        return np.empty((0, 4), dtype=np.int32)
    rounded = np.rint(np.asarray(segments, dtype=np.float64)).astype(np.int32)
    lengths = np.hypot(rounded[:, 2] - rounded[:, 0], rounded[:, 3] - rounded[:, 1])
    order = np.lexsort(
        (rounded[:, 3], rounded[:, 2], rounded[:, 1], rounded[:, 0], -lengths)
    )
    return rounded[order]


def _find(parent, item):
    root = item
    while parent[root] != root:
        root = parent[root]
    while parent[item] != item:
        next_item = parent[item]
        parent[item] = root
        item = next_item
    return root


def _union(parent, rank, first, second):
    root_first = _find(parent, first)
    root_second = _find(parent, second)
    if root_first == root_second:
        return
    if rank[root_first] < rank[root_second]:
        root_first, root_second = root_second, root_first
    parent[root_second] = root_first
    if rank[root_first] == rank[root_second]:
        rank[root_first] += 1


def _merge_group(group):
    if len(group) == 1:
        return group[0]

    vectors = group[:, 2:4] - group[:, :2]
    angles = np.arctan2(vectors[:, 1], vectors[:, 0]) % np.pi
    weights = np.hypot(vectors[:, 0], vectors[:, 1])
    total_weight = float(np.sum(weights))
    sin_sum = float(np.sum(weights * np.sin(2.0 * angles)))
    cos_sum = float(np.sum(weights * np.cos(2.0 * angles)))
    theta = 0.5 * math.atan2(sin_sum, cos_sum)
    direction = np.asarray([math.cos(theta), math.sin(theta)], dtype=np.float64)
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    midpoints = (group[:, :2] + group[:, 2:4]) * 0.5
    offset = float(np.sum(weights * (midpoints @ normal)) / total_weight)
    origin = offset * normal
    projections = np.concatenate(
        ((group[:, :2] - origin) @ direction, (group[:, 2:4] - origin) @ direction)
    )
    first = origin + float(np.min(projections)) * direction
    second = origin + float(np.max(projections)) * direction
    return np.concatenate((first, second))


def merge_segments(segments, max_gap, merge_distance, angle_tolerance_deg=3):
    """Merge compatible line segments with bounded, order-independent grouping."""
    max_gap = float(max_gap)
    merge_distance = float(merge_distance)
    angle_tolerance_deg = float(angle_tolerance_deg)
    if not math.isfinite(max_gap) or max_gap < 0:
        raise ValueError("max_gap must be a finite non-negative number.")
    if not math.isfinite(merge_distance):
        raise ValueError("merge_distance must be finite.")
    if not math.isfinite(angle_tolerance_deg) or not 0 <= angle_tolerance_deg <= 90:
        raise ValueError("angle_tolerance_deg must be between 0 and 90 degrees.")

    raw = _as_segments(segments)
    if not len(raw):
        return np.empty((0, 4), dtype=np.int32)
    lengths_raw = np.hypot(raw[:, 2] - raw[:, 0], raw[:, 3] - raw[:, 1])
    raw = raw[lengths_raw > _EPS]
    if not len(raw):
        return np.empty((0, 4), dtype=np.int32)
    canonical, canonical_order = _canonicalize(raw)
    vectors = canonical[:, 2:4] - canonical[:, :2]
    lengths = np.hypot(vectors[:, 0], vectors[:, 1])
    if merge_distance <= 0:
        return _ordered_int_segments(list(raw))

    # Bound pairwise working memory; untouched excess segments remain outputs.
    longest_order = np.argsort(-lengths, kind="stable")
    process_order = longest_order[:_MAX_MERGE_SEGMENTS]
    passthrough_order = longest_order[_MAX_MERGE_SEGMENTS:]
    work = canonical[process_order]
    work_original = raw[canonical_order[process_order]]
    work_lengths = lengths[process_order]
    work_vectors = work[:, 2:4] - work[:, :2]
    unit = work_vectors / work_lengths[:, None]
    theta = np.arctan2(work_vectors[:, 1], work_vectors[:, 0]) % np.pi
    count = len(work)

    parent = np.arange(count, dtype=np.int32)
    rank = np.zeros(count, dtype=np.uint8)
    angle_limit = math.radians(float(angle_tolerance_deg)) + _EPS
    gap_limit = float(max_gap) + _EPS
    distance_limit = float(merge_distance) + _EPS
    all_indices = np.arange(count, dtype=np.int32)

    for block_start in range(0, count, _PAIR_BLOCK_SIZE):
        block_end = min(block_start + _PAIR_BLOCK_SIZE, count)
        row_indices = all_indices[block_start:block_end]
        angle_delta = np.abs(theta[row_indices, None] - theta[None, :])
        angle_delta = np.minimum(angle_delta, np.pi - angle_delta)
        upper_triangle = all_indices[None, :] > row_indices[:, None]
        row_offsets, columns = np.nonzero((angle_delta <= angle_limit) & upper_triangle)
        if not len(columns):
            continue

        first_indices = row_indices[row_offsets]
        second_indices = columns
        first_is_longer = work_lengths[first_indices] >= work_lengths[second_indices]
        reference_indices = np.where(first_is_longer, first_indices, second_indices)
        short_indices = np.where(first_is_longer, second_indices, first_indices)

        reference_start = work[reference_indices, :2]
        reference_unit = unit[reference_indices]
        reference_length = work_lengths[reference_indices]
        short_start = work[short_indices, :2]
        short_end = work[short_indices, 2:4]
        start_delta = short_start - reference_start
        end_delta = short_end - reference_start

        start_distance = np.abs(
            reference_unit[:, 0] * start_delta[:, 1]
            - reference_unit[:, 1] * start_delta[:, 0]
        )
        end_distance = np.abs(
            reference_unit[:, 0] * end_delta[:, 1]
            - reference_unit[:, 1] * end_delta[:, 0]
        )
        start_projection = np.sum(start_delta * reference_unit, axis=1)
        end_projection = np.sum(end_delta * reference_unit, axis=1)
        low = np.minimum(start_projection, end_projection)
        high = np.maximum(start_projection, end_projection)
        gap = np.maximum(np.maximum(low - reference_length, -high), 0.0)
        linked = (
            (start_distance <= distance_limit)
            & (end_distance <= distance_limit)
            & (gap <= gap_limit)
        )

        for first_index, second_index in zip(
            first_indices[linked], second_indices[linked]
        ):
            _union(parent, rank, int(first_index), int(second_index))

    roots = np.asarray([_find(parent, index) for index in range(count)])
    groups = {}
    for index, root in enumerate(roots):
        groups.setdefault(int(root), []).append(index)

    merged = []
    for member_indices in groups.values():
        members = work[member_indices]
        if len(member_indices) == 1:
            merged.append(work_original[member_indices[0]])
        else:
            merged.append(_merge_group(members))
    if len(passthrough_order):
        merged.extend(raw[canonical_order[passthrough_order]])
    return _ordered_int_segments(merged)


# ---------------------------------------------------------------------------
# Edge preparation
# ---------------------------------------------------------------------------

_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def estimate_noise_sigma(gray):
    """Robust noise standard deviation (Immerkaer's Laplacian method, median form)."""
    values = np.asarray(gray, dtype=np.float32)
    if values.ndim != 2 or min(values.shape) < 8:
        return 0.0
    response = cv2.filter2D(values, cv2.CV_32F, _NOISE_KERNEL, borderType=cv2.BORDER_REFLECT)
    response = response[1:-1, 1:-1]
    # The kernel has an L2 norm of 6, so iid noise gives a response std of 6*sigma.
    return float(1.4826 * np.median(np.abs(response)) / 6.0)


def _denoise(gray, sigma, strong, scale=1.0):
    if scale <= 0:
        return cv2.GaussianBlur(gray, (5, 5), 1.0)
    if strong or sigma >= 6.0:
        # Heavy noise: non-local means keeps edges far better than a Gaussian.
        strength = float(np.clip(1.1 * sigma, 6.0, 40.0)) * scale
        out = cv2.fastNlMeansDenoising(gray, None, h=strength, templateWindowSize=5,
                                       searchWindowSize=15)
        return cv2.GaussianBlur(out, (5, 5), 1.0)
    if sigma >= 2.0:
        out = cv2.bilateralFilter(gray, 7, 2.5 * sigma + 8.0, 3.0)
        return cv2.GaussianBlur(out, (5, 5), 1.0)
    return cv2.GaussianBlur(gray, (5, 5), 1.0)


class EdgeData:
    """Edge map plus everything detectors need to verify candidates."""

    def __init__(self, gray, smooth, gx, gy, edges, sigma, high, low):
        self.gray = gray
        self.smooth = smooth
        self.gx = gx
        self.gy = gy
        self.edges = edges
        self.sigma = sigma
        self.high = high
        self.low = low
        self.height, self.width = gray.shape
        self.dimension = float(min(gray.shape))
        ys, xs = np.nonzero(edges)
        self.xs = xs.astype(np.float32)
        self.ys = ys.astype(np.float32)
        gxs = gx[ys, xs]
        gys = gy[ys, xs]
        norm = np.hypot(gxs, gys) + _EPS
        self.ux = (gxs / norm).astype(np.float32)
        self.uy = (gys / norm).astype(np.float32)
        self._nearest = None
        self._lsd_mask = None
        self._stroke = None
        self._grid = None

    def edges_near(self, x, y, reach):
        """Indices of the edge pixels within ``reach`` of ``(x, y)`` (grid lookup, no full scan)."""
        cell = max(1.0, float(reach))
        if self._grid is None or self._grid[0] != cell:
            key = (self.ys // cell).astype(np.int64) * 100003 + (self.xs // cell).astype(np.int64)
            order = np.argsort(key, kind="stable")
            self._grid = (cell, order, key[order])
        _, order, keys = self._grid
        gx, gy = int(x // cell), int(y // cell)
        parts = []
        for row in (gy - 1, gy, gy + 1):
            for col in (gx - 1, gx, gx + 1):
                if col < 0 or row < 0:
                    continue
                k = row * 100003 + col
                lo, hi = np.searchsorted(keys, k, "left"), np.searchsorted(keys, k, "right")
                if hi > lo:
                    parts.append(order[lo:hi])
        if not parts:
            return np.empty(0, dtype=np.int64)
        index = np.concatenate(parts)
        close = (self.xs[index] - x) ** 2 + (self.ys[index] - y) ** 2 <= reach * reach
        return index[close]

    def stroke_width(self):
        """Typical stroke width of the drawing (cached; 0 when there are no strokes)."""
        if self._stroke is None:
            self._stroke = _stroke_width(self)
        return self._stroke

    def lsd_mask(self):
        """Mask of segments accepted by LSD, whose a-contrario test controls false alarms."""
        if self._lsd_mask is None:
            mask = np.zeros(self.gray.shape, dtype=np.uint8)
            try:
                detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
                found = detector.detect(self.smooth)[0]
            except cv2.error:
                found = None
            if found is not None:
                for x1, y1, x2, y2 in found.reshape(-1, 4):
                    cv2.line(mask, (int(round(x1)), int(round(y1))),
                             (int(round(x2)), int(round(y2))), 255, 3)
            self._lsd_mask = mask
        return self._lsd_mask

    def without_circles(self, circles, tolerance=3.0):
        """Copy of this edge data with the rims of ``circles`` removed ("explain away")."""
        circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3)
        if not len(circles) or self.count == 0:
            return self
        drop = np.zeros(self.count, dtype=bool)
        for cx, cy, r in circles:
            dx, dy = self.xs - cx, self.ys - cy
            dist = np.hypot(dx, dy) + _EPS
            drop |= (np.abs(dist - r) <= max(tolerance, 0.05 * r)) & (
                np.abs(self.ux * dx / dist + self.uy * dy / dist) >= 0.8)
        edges = self.edges.copy()
        edges[self.ys[drop].astype(int), self.xs[drop].astype(int)] = 0
        clone = EdgeData(self.gray, self.smooth, self.gx, self.gy, edges,
                         self.sigma, self.high, self.low)
        clone._lsd_mask = self._lsd_mask
        return clone

    def without_lines(self, lines, width=2.5):
        """Copy of this edge data with pixels lying on ``lines`` removed."""
        lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
        if not len(lines) or self.count == 0:
            return self
        mask = np.zeros(self.edges.shape, dtype=np.uint8)
        for x1, y1, x2, y2 in lines:
            cv2.line(mask, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))),
                     255, int(2 * width + 1))
        edges = self.edges.copy()
        edges[mask > 0] = 0
        clone = EdgeData(self.gray, self.smooth, self.gx, self.gy, edges,
                         self.sigma, self.high, self.low)
        clone._lsd_mask = self._lsd_mask
        return clone

    @property
    def count(self):
        return len(self.xs)

    def nearest(self):
        """Distance to, and index of, the nearest edge pixel for every pixel."""
        if self._nearest is None:
            inverted = np.where(self.edges > 0, 0, 255).astype(np.uint8)
            if self.count == 0:
                dist = np.full(inverted.shape, 1e6, dtype=np.float32)
                labels = np.zeros(inverted.shape, dtype=np.int32)
            else:
                dist, labels = cv2.distanceTransformWithLabels(
                    inverted, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
                )
            self._nearest = (dist, labels)
        return self._nearest


def prepare_edges(gray, strong_denoise=False, equalize=True, sensitivity=100.0,
                  denoise_strength=100.0):
    """Return ``EdgeData`` with self-calibrated Canny thresholds.

    ``sensitivity`` (percent) scales the calibrated threshold: above 100 keeps
    fainter edges, below 100 keeps only stronger ones. ``denoise_strength``
    (percent) scales the automatic denoising.
    """
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    sigma = estimate_noise_sigma(gray)
    work = _denoise(gray, sigma, strong_denoise, max(0.0, denoise_strength) / 100.0)
    if equalize:
        # Local contrast equalisation keeps faint edges in shadow and bright
        # regions comparable so one threshold serves the whole frame.
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        work = clahe.apply(work)
        work = cv2.GaussianBlur(work, (3, 3), 0.8)

    gx = cv2.Sobel(work, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(work, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.abs(gx) + np.abs(gy)  # same L1 norm cv2.Canny uses by default

    top = float(np.percentile(magnitude, 99.5))
    # The threshold must sit just above the noise, not above the strong
    # structure or the median gradient (which is texture, not noise, when objects
    # fill most of the frame): on a clean image with a flat background an Otsu-style split
    # would follow the strongest details and drop weaker, real outlines (the
    # rim of a silver coin on white). Texture is handled by the density guard
    # below, which raises the threshold only when the edge map is too dense.
    noise_floor = 14.0 * sigma
    high = max(noise_floor, 24.0)
    high = min(high, 0.6 * top) if top > 24.0 else high
    low = 0.4 * high
    high /= max(sensitivity, 5.0) / 100.0
    low = 0.4 * high
    edges = cv2.Canny(work, low, high)
    # Dense edge maps mean texture, not structure: raise the threshold until the
    # edge density is plausible so texture cannot drown out real geometry.
    for _ in range(20):
        if np.count_nonzero(edges) <= 0.06 * edges.size:
            break
        high *= 1.25
        low = 0.4 * high
        edges = cv2.Canny(work, low, high)
    # Faint edges next to very strong ones (a pale panel on a pale page next to
    # black strokes) are background, not geometry: drop edges far weaker than the
    # strong edges of the same image.
    ys, xs = np.nonzero(edges)
    if len(xs) > 50:
        magnitude = np.hypot(gx[ys, xs], gy[ys, xs])
        strong = float(np.percentile(magnitude, 95))
        if strong > 8.0 * high:
            weak = magnitude < 0.12 * strong
            edges = edges.copy()
            edges[ys[weak], xs[weak]] = 0
    return EdgeData(gray, work, gx, gy, edges, sigma, high, low)


# ---------------------------------------------------------------------------
# Shared geometry
# ---------------------------------------------------------------------------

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


def _circle_support(ed, cx, cy, r, samples=180):
    angles = np.linspace(0.0, 2 * math.pi, samples, endpoint=False)
    nx, ny = np.cos(angles), np.sin(angles)
    inside, supported = _supported_samples(ed, cx + r * nx, cy + r * ny, nx, ny)
    visible = int(inside.sum())
    if visible == 0:
        return 0.0, 0
    return float(supported.sum()) / visible, visible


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


# ---------------------------------------------------------------------------
# Lines (also used for broken / dashed lines)
# ---------------------------------------------------------------------------

def _hough_line_candidates(edges, threshold, limit):
    threshold = int(max(1, threshold))
    if hasattr(cv2, "HoughLinesWithAccumulator"):
        found = cv2.HoughLinesWithAccumulator(edges, 1, math.pi / 360.0, threshold)
        if found is None:
            return []
        found = found.reshape(-1, 3)
        return [(float(r), float(t)) for r, t, _ in found[:limit]]
    found = cv2.HoughLines(edges, 1, math.pi / 360.0, threshold)
    if found is None:
        return []
    return [(float(r), float(t)) for r, t in found.reshape(-1, 2)[:limit]]


def _stroke_width(ed):
    """Typical thickness of the strokes (the minority colour) in pixels, 0 if unknown."""
    _, binary = cv2.threshold(ed.gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = binary == 255 if np.count_nonzero(binary) < 0.5 * binary.size else binary == 0
    # only line drawings have strokes; large dark areas (photos) are not strokes
    if np.count_nonzero(ink) < 50 or np.count_nonzero(ink) > 0.15 * ink.size:
        return 0.0
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist >= 1.0)
    if np.count_nonzero(ridge) < 20:
        return 0.0
    return float(min(2.0 * np.median(dist[ridge]), 0.03 * ed.dimension))


def _merge_stroke_edges(ed, lines, max_separation):
    """Replace the two edges of one stroke or strip by its centre line.

    Two parallel lines that overlap along their length and lie close together
    are the two sides of a bar when their edges have opposite polarity (dark to
    light on one, light to dark on the other). Same-polarity parallel lines are
    separate steps and are left alone.
    """
    lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
    if len(lines) < 2:
        return lines
    items = [tuple(seg) for seg in lines]

    def frame(line):
        x1, y1, x2, y2 = line
        length = math.hypot(x2 - x1, y2 - y1) + _EPS
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        return ux, uy, -uy, ux, length

    def polarity(line):
        ux, uy, nx, ny, length = frame(line)
        along = (ed.xs - line[0]) * ux + (ed.ys - line[1]) * uy
        across = (ed.xs - line[0]) * nx + (ed.ys - line[1]) * ny
        near = (along >= 0) & (along <= length) & (np.abs(across) <= 3.0)
        if int(near.sum()) < 8:
            return 0.0
        return float(np.mean(ed.ux[near] * nx + ed.uy[near] * ny))

    changed = True
    while changed and len(items) > 1:
        changed = False
        sign = [polarity(seg) for seg in items]
        best = None
        for i in range(len(items)):
            ux, uy, nx, ny, length_i = frame(items[i])
            for j in range(i + 1, len(items)):
                if sign[i] * sign[j] >= -0.09:      # need opposite polarity, clearly
                    continue
                a = items[j]
                _, _, _, _, length_j = frame(a)
                if abs((a[2] - a[0]) * ux + (a[3] - a[1]) * uy) < 0.985 * length_j:
                    continue                          # not parallel (within ~10 degrees)
                off = [(a[0] - items[i][0]) * nx + (a[1] - items[i][1]) * ny,
                       (a[2] - items[i][0]) * nx + (a[3] - items[i][1]) * ny]
                separation = abs(0.5 * (off[0] + off[1]))
                if not (2.5 <= separation <= max_separation) or abs(off[0] - off[1]) > 0.35 * separation + 3.0:
                    continue
                span_i = (0.0, length_i)
                t = [(a[0] - items[i][0]) * ux + (a[1] - items[i][1]) * uy,
                     (a[2] - items[i][0]) * ux + (a[3] - items[i][1]) * uy]
                overlap = min(span_i[1], max(t)) - max(span_i[0], min(t))
                if overlap < 0.6 * min(length_i, length_j):
                    continue
                if best is None or separation < best[0]:
                    best = (separation, i, j, ux, uy, nx, ny, off, t, length_i)
        if best is not None:
            _, i, j, ux, uy, nx, ny, off, t, length_i = best
            x0, y0 = items[i][0], items[i][1]
            lo, hi = min(0.0, min(t)), max(length_i, max(t))
            centre = 0.25 * (off[0] + off[1])
            merged = (x0 + ux * lo + nx * centre, y0 + uy * lo + ny * centre,
                      x0 + ux * hi + nx * centre, y0 + uy * hi + ny * centre)
            items = [item for k, item in enumerate(items) if k not in (i, j)] + [merged]
            changed = True
    return np.asarray(items, dtype=np.float64).reshape(-1, 4)


def merge_close_parallel(lines, max_separation, angle_tolerance_deg=3.0, min_overlap=0.4):
    """Merge lines that run almost on top of each other into one line.

    Two lines of the same direction that are closer than ``max_separation`` and
    overlap along most of the shorter one describe the same strip: the two
    sides of a mortar joint, or a thick stroke found twice. They become one line
    through their length-weighted centre that covers both extents.
    """
    items = [tuple(float(v) for v in seg) for seg in np.asarray(lines, dtype=np.float64).reshape(-1, 4)]
    if len(items) < 2:
        return np.asarray(items, dtype=np.float64).reshape(-1, 4)
    cos_tol = math.cos(math.radians(angle_tolerance_deg))

    def geometry(seg):
        length = math.hypot(seg[2] - seg[0], seg[3] - seg[1]) + _EPS
        return (seg[2] - seg[0]) / length, (seg[3] - seg[1]) / length, length

    changed = True
    while changed:
        changed = False
        order = sorted(range(len(items)), key=lambda k: -geometry(items[k])[2])
        for rank, i in enumerate(order):
            ux, uy, length_i = geometry(items[i])
            nx, ny = -uy, ux
            x0, y0 = items[i][0], items[i][1]
            for j in order[rank + 1:]:
                seg = items[j]
                ax, ay, length_j = geometry(seg)
                if abs(ax * ux + ay * uy) < cos_tol:
                    continue
                off = [(seg[0] - x0) * nx + (seg[1] - y0) * ny, (seg[2] - x0) * nx + (seg[3] - y0) * ny]
                if max(abs(off[0]), abs(off[1])) > max_separation:
                    continue
                t = [(seg[0] - x0) * ux + (seg[1] - y0) * uy, (seg[2] - x0) * ux + (seg[3] - y0) * uy]
                if min(length_i, max(t)) - max(0.0, min(t)) < min_overlap * length_j:
                    continue
                centre = 0.5 * (off[0] + off[1]) * length_j / (length_i + length_j)
                lo, hi = min(0.0, min(t)), max(length_i, max(t))
                merged = (x0 + ux * lo + nx * centre, y0 + uy * lo + ny * centre,
                          x0 + ux * hi + nx * centre, y0 + uy * hi + ny * centre)
                items = [item for k, item in enumerate(items) if k not in (i, j)] + [merged]
                changed = True
                break
            if changed:
                break
    return np.asarray(items, dtype=np.float64).reshape(-1, 4)


def drop_border_lines(lines, width, height, tolerance):
    """Remove lines that only trace the edge of the image itself."""
    lines = np.asarray(lines).reshape(-1, 4)
    if not len(lines):
        return lines
    x1, y1, x2, y2 = lines.T
    on_edge = ((np.maximum(x1, x2) <= tolerance) | (np.minimum(x1, x2) >= width - 1 - tolerance)
               | (np.maximum(y1, y2) <= tolerance) | (np.minimum(y1, y2) >= height - 1 - tolerance))
    # A line that runs along a border within a few degrees and stays close to it is the
    # picture's edge too (a vignette or a scan border leaves a slightly tilted edge).
    wide = 2.5 * tolerance
    flat = np.abs(y2 - y1) <= 0.1 * np.maximum(np.abs(x2 - x1), 1.0)
    upright = np.abs(x2 - x1) <= 0.1 * np.maximum(np.abs(y2 - y1), 1.0)
    on_edge |= flat & ((np.maximum(y1, y2) <= wide) | (np.minimum(y1, y2) >= height - 1 - wide))
    on_edge |= upright & ((np.maximum(x1, x2) <= wide) | (np.minimum(x1, x2) >= width - 1 - wide))
    return lines[~on_edge]


def _side_level(ed, p, direction, along, offset, width):
    """Median brightness of the band beside the line between two distances along it."""
    vx, vy = direction
    nx, ny = -vy, vx
    start, end = along
    steps = max(int(abs(end - start)), 2)
    ts = np.linspace(start, end, steps)[:, None]
    ds = np.linspace(offset, offset + width, 5)[None, :]
    xs = np.rint(p[0] + vx * ts + nx * ds).astype(int)
    ys = np.rint(p[1] + vy * ts + ny * ds).astype(int)
    ok = (xs >= 0) & (xs < ed.width) & (ys >= 0) & (ys < ed.height)
    if ok.sum() < 8:
        return None
    return float(np.median(ed.smooth[ys[ok], xs[ok]]))


def _gap_is_occluded(ed, p, q, direction, stroke):
    """Is the empty stretch between two pieces of a line hidden behind something?

    Whatever hides a line either has an outline that crosses the line at both
    ends of the hidden stretch (on both sides of it), or at least changes what
    lies beside the line: the colour next to the stretch differs from the colour
    next to the visible pieces. Plain background shows neither, so a line is not
    continued through it.
    """
    vx, vy = direction
    nx, ny = -vy, vx
    d = ed.dimension
    reach = max(8.0, 0.012 * d, 3.0 * stroke)
    side = 0.5 * stroke + 3.0
    crossed = True
    for ex, ey in (p, q):
        near = ed.edges_near(ex, ey, reach)
        crossing = near[np.abs(ed.ux[near] * nx + ed.uy[near] * ny) < 0.85]
        offset = (ed.xs[crossing] - ex) * nx + (ed.ys[crossing] - ey) * ny
        if (offset > side).sum() < 4 or (offset < -side).sum() < 4:
            crossed = False
            break
    if crossed:
        return True
    # a faint cover leaves no outline: compare the colour beside the stretch with
    # the colour beside the pieces on either side of it
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    reference = min(max(0.08 * d, 20.0), length)
    width = max(6.0, 0.01 * d)
    delta = max(5.0, 1.5 * ed.sigma)
    for sign in (1.0, -1.0):
        inside = _side_level(ed, p, direction, (0.2 * length, 0.8 * length), sign * side, sign * width)
        before = _side_level(ed, p, direction, (-reference, 0.0), sign * side, sign * width)
        after = _side_level(ed, p, direction, (length, length + reference), sign * side, sign * width)
        levels = [v for v in (before, after) if v is not None]
        if inside is not None and levels and abs(inside - float(np.mean(levels))) >= delta:
            return True
    return False


def _faint_continuation(ed, p, q, direction, band=3.0, scale=0.75, need=0.8):
    """Does a faint edge, facing the same way, run on along the stretch from ``p`` to ``q``?

    The edge map keeps only edges above a threshold, so a groove or a road edge
    whose contrast dips for a while leaves a hole in it. The gradient there is
    still weak but present, line-like and aligned; in texture it is not.
    """
    vx, vy = direction
    nx, ny = -vy, vx
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    if length < 2.0:
        return True
    ts = np.arange(0.0, length, 1.0)[:, None]
    ds = np.arange(-band, band + 1.0)[None, :]
    xs = np.rint(p[0] + vx * ts + nx * ds).astype(int)
    ys = np.rint(p[1] + vy * ts + ny * ds).astype(int)
    inside = (xs >= 0) & (xs < ed.width) & (ys >= 0) & (ys < ed.height)
    xs, ys = np.clip(xs, 0, ed.width - 1), np.clip(ys, 0, ed.height - 1)
    gx, gy = ed.gx[ys, xs], ed.gy[ys, xs]
    magnitude = np.hypot(gx, gy) + _EPS
    aligned = (np.abs(gx * nx + gy * ny) / magnitude >= 0.94) & (magnitude >= scale * ed.low) & inside
    return float(aligned.any(axis=1).mean()) >= need


def _extend_segments(ed, segments, band, gap):
    """Lengthen each segment at both ends while edges keep following its direction.

    A real line is rarely perfectly straight: a groove or a road edge drifts a
    few pixels over its length and leaves the narrow band used to find it. The
    ends are therefore grown along edge pixels that lie in a somewhat wider band,
    face the same way, and continue without a break longer than ``gap``.
    """
    grown = []
    for x1, y1, x2, y2 in np.asarray(segments, dtype=np.float64).reshape(-1, 4):
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1.0:
            grown.append((x1, y1, x2, y2))
            continue
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        nx, ny = -uy, ux
        across = (ed.xs - x1) * nx + (ed.ys - y1) * ny
        follows = (np.abs(across) <= band) & (np.abs(ed.ux * nx + ed.uy * ny) >= 0.94)
        along = ((ed.xs[follows] - x1) * ux + (ed.ys[follows] - y1) * uy)
        low, high = 0.0, length
        for position in np.sort(along[along > length]):
            if position - high > gap:
                break
            high = max(high, position)
        for position in np.sort(along[along < 0.0])[::-1]:
            if low - position > gap:
                break
            low = min(low, position)
        grown.append((x1 + ux * low, y1 + uy * low, x1 + ux * high, y1 + uy * high))
    return np.asarray(grown, dtype=np.float64).reshape(-1, 4)


def detect_lines(ed, broken=False, cfg=None):
    """Detect straight lines.

    The *standard* Hough transform is used on purpose: every edge pixel votes
    for the full infinite line, so dashed or interrupted lines still build a
    strong peak. Each peak is then verified and given its real extent by
    walking the supporting edge pixels along the line (``chains``), allowing
    gaps up to ``max_gap`` for broken lines and only tiny gaps otherwise.
    """
    d = ed.dimension
    if ed.count < 10:
        return np.empty((0, 4), dtype=np.int32)

    # defaults: standard 8 % length / 1.5 % gap; broken 10 % / 20 %, 22 % visible
    min_length = max(6.0, _get(cfg, "min_line_length_pct", 10.0 if broken else 8.0) / 100.0 * d)
    max_gap = max(2.0, _get(cfg, "max_gap_pct", 30.0 if broken else 1.5) / 100.0 * d)
    stroke = _stroke_width(ed)
    # a line crossing a thick stroke leaves a gap about as wide as that stroke
    max_gap = max(max_gap, 3.0 * stroke)
    max_lines = int(_get(cfg, "max_lines", 200))
    if broken:
        min_duty = _get(cfg, "min_dash_fill_pct", 22.0) / 100.0
        vote_threshold = max(14, int(0.04 * d))
    else:
        min_duty = 0.75
        vote_threshold = max(18, int(0.06 * d))
    max_angle_dev = _get(cfg, "max_angle_dev_deg", 90.0)
    occluded_only = bool(_get(cfg, "occluded_gaps_only", 0.0))
    small_gap = max(3.0 * stroke, 0.015 * d, 8.0)
    # A stretch that something hides may be longer than an ordinary gap.
    hidden_gap = max(max_gap, _get(cfg, "occluded_max_gap_pct", 0.0) / 100.0 * d)
    # The length limit is for the finished line: a long line is often found in
    # shorter pieces, which only reach that length once they are merged.
    piece_length = min_length if occluded_only else max(6.0, 0.7 * min_length)
    # A faint edge may carry a line on across a longer stretch than a plain gap.
    # Partial edges decide what may be skipped by what hides it (occluded_only), so
    # for them a faint stretch is not enough.
    faint_limit = 0.0 if occluded_only else 0.45 * d
    dash_gap = 3.5
    min_dash = 4.0
    lsd = ed.lsd_mask()
    lsd_need = 0.4 if broken else 0.7

    candidates = _hough_line_candidates(ed.edges, vote_threshold, 500)
    claimed = np.zeros(ed.count, dtype=bool)
    cos_limit = _COS(math.radians(25.0))
    segments = []

    for rho, theta in candidates:
        c, s = math.cos(theta), math.sin(theta)
        align = np.abs(ed.ux * c + ed.uy * s) >= cos_limit
        mask = (np.abs(ed.xs * c + ed.ys * s - rho) <= 2.2) & align & ~claimed
        if mask.sum() < min_dash * 2:
            continue
        refined = False
        for tolerance in (2.2, 1.6):
            points = np.column_stack((ed.xs[mask], ed.ys[mask])).astype(np.float32)
            if len(points) < 5:
                break
            vx, vy, x0, y0 = [float(v[0]) for v in cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)]
            c, s = -vy, vx
            rho = x0 * c + y0 * s
            align = np.abs(ed.ux * c + ed.uy * s) >= cos_limit
            mask = (np.abs(ed.xs * c + ed.ys * s - rho) <= tolerance) & align & ~claimed
            refined = True
        if not refined or mask.sum() < min_dash * 2:
            continue

        index = np.nonzero(mask)[0]
        t = ed.xs[index] * vx + ed.ys[index] * vy
        order = np.argsort(t)
        index, t = index[order], t[order]

        # Dashes: runs of supporting pixels separated by less than ``dash_gap``.
        cuts = np.nonzero(np.diff(t) > dash_gap)[0]
        starts = np.concatenate(([0], cuts + 1))
        ends = np.concatenate((cuts, [len(t) - 1]))
        dashes = [(t[a], t[b], a, b) for a, b in zip(starts, ends) if t[b] - t[a] >= min_dash]
        if not dashes:
            continue

        # Chains: dashes separated by no more than ``max_gap``.
        chain = [dashes[0]]
        faint = []                      # stretches of this chain bridged by a faint edge
        chains = []
        t0 = x0 * vx + y0 * vy
        for dash in dashes[1:]:
            gap = dash[0] - chain[-1][1]
            p_end = (x0 + (chain[-1][1] - t0) * vx, y0 + (chain[-1][1] - t0) * vy)
            q_start = (x0 + (dash[0] - t0) * vx, y0 + (dash[0] - t0) * vy)
            bridge = gap <= (hidden_gap if occluded_only else max_gap)
            if bridge and occluded_only and gap > small_gap:
                # a long stretch may only be skipped if something hides it
                bridge = _gap_is_occluded(ed, p_end, q_start, (vx, vy), stroke)
            faint_bridge = (not bridge and gap <= faint_limit
                            and _faint_continuation(ed, p_end, q_start, (vx, vy)))
            if bridge or faint_bridge:
                if faint_bridge:
                    faint.append((chain[-1][1], dash[0]))
                chain.append(dash)
            else:
                chains.append((chain, faint))
                chain, faint = [dash], []
        chains.append((chain, faint))

        for chain, faint in chains:
            start, end = chain[0][0], chain[-1][1]
            span = end - start
            if span < piece_length:
                continue
            covered = sum(item[1] - item[0] for item in chain) + sum(b - a for a, b in faint)
            if covered / span < min_duty:
                continue
            if max_angle_dev < 90.0:
                chain_pixels = index[chain[0][2]:chain[-1][3] + 1]
                deviation = np.degrees(np.arccos(np.clip(
                    np.abs(ed.ux[chain_pixels] * c + ed.uy[chain_pixels] * s), 0.0, 1.0)))
                if float(np.median(deviation)) > max_angle_dev:
                    continue
            t0 = x0 * vx + y0 * vy
            p1 = (x0 + (start - t0) * vx, y0 + (start - t0) * vy)
            p2 = (x0 + (end - t0) * vx, y0 + (end - t0) * vy)
            # a-contrario check: the line must also be seen by LSD along its length
            steps = max(int(span), 2)
            sx = np.rint(np.linspace(p1[0], p2[0], steps)).astype(int)
            sy = np.rint(np.linspace(p1[1], p2[1], steps)).astype(int)
            okp = (sx >= 0) & (sx < ed.width) & (sy >= 0) & (sy < ed.height)
            if faint:                   # LSD does not see faint stretches; judge the rest
                along = np.linspace(start, end, steps)
                for a, b in faint:
                    okp &= ~((along >= a) & (along <= b))
            if okp.sum() < 2 or (lsd[sy[okp], sx[okp]] > 0).mean() < lsd_need:
                continue
            segments.append((p1[0], p1[1], p2[0], p2[1]))
            claimed[index[chain[0][2]:chain[-1][3] + 1]] = True

    if not segments:
        return np.empty((0, 4), dtype=np.int32)
    if not occluded_only:      # a partial edge is cut to what is seen; its arcs would be mistaken for chords
        segments = _extend_segments(ed, segments, band=max(3.5, 1.5 * stroke), gap=small_gap)
    merged = merge_segments(
        np.asarray(segments, dtype=np.float64),
        # when only hidden stretches may be skipped, the chains already decided that;
        # do not let the final merge close plain gaps again
        max_gap=(min(max_gap, small_gap) if occluded_only else max_gap) if broken else max(max_gap, 0.0),
        # both edges of a thick stroke are one line: merge across its thickness
        merge_distance=max(3.0, (0.025 if broken else 0.012) * d, 1.3 * stroke),
    )
    # a strip (road marking, tape, bar) is one line, however wide it is drawn
    merged = _merge_stroke_edges(ed, merged, max(0.035 * d, 2.2 * stroke))
    merged = merged[np.hypot(merged[:, 2] - merged[:, 0], merged[:, 3] - merged[:, 1]) >= min_length]
    merged = merged[:max_lines]
    merged[:, (0, 2)] = np.clip(merged[:, (0, 2)], 0, ed.width - 1)
    merged[:, (1, 3)] = np.clip(merged[:, (1, 3)], 0, ed.height - 1)
    return merged


# ---------------------------------------------------------------------------
# Dashed lines and dashed circles (dash-level detection)
# ---------------------------------------------------------------------------

def _find_dashes(ed, cfg=None):
    """Every dash, dot or short stroke of the image as ``(cx, cy, length, width, theta)``.

    A dash is a connected blob that differs from its local background (a large
    median filter), so dark-on-light and light-on-dark both work and thick
    strokes need no edge pairing.
    """
    d = ed.dimension
    gray = ed.gray
    kernel = int(np.clip(round(0.08 * d), 15, 101)) | 1
    background = cv2.medianBlur(gray, kernel)
    diff = cv2.absdiff(cv2.GaussianBlur(gray, (3, 3), 0.8), background)
    sensitivity = max(5.0, _get(cfg, "edge_sensitivity_pct", 100.0)) / 100.0
    strong = float(np.percentile(diff, 99.5))
    threshold = max(18.0, 6.0 * ed.sigma, 0.35 * strong) / sensitivity
    min_area = max(8.0, (0.004 * d) ** 2)
    dashes = []
    # Texture breaks into hundreds of small blobs. Real dashes are few and clearly
    # stronger than their surroundings, so when there are too many blobs only the
    # strongest ones are kept (the threshold is raised until the count is sane).
    for _attempt in range(8):
        mask = (diff > threshold).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return []
        dashes = _blobs_to_dashes(contours, hierarchy, d, min_area)
        if len(dashes) <= _MAX_DASHES:
            break
        threshold *= 1.35
    if len(dashes) > _MAX_DASHES:
        return []
    return dashes


_MAX_DASHES = 450


def _blobs_to_dashes(contours, hierarchy, d, min_area):
    dashes = []
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] != -1 or hierarchy[0][i][2] != -1:
            continue  # holes, and rings (a closed outline is not a dash)
        (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
        # contour area of a 2 px wide dash is tiny, so count the pixels it spans
        if (max(w, h) + 1.0) * (min(w, h) + 1.0) < min_area:
            continue
        length, width = max(w, h), min(w, h)
        if width > 0.12 * d:
            continue
        theta = math.radians(angle if w >= h else angle + 90.0)
        dashes.append((cx, cy, length, max(width, 1.0), theta))
    return dashes


def _axis_gap(theta_a, theta_b):
    delta = abs(theta_a - theta_b) % math.pi
    return min(delta, math.pi - delta)


def detect_dashed(ed, cfg=None):
    """Dashed (or solid) straight lines and dashed circles, found dash by dash.

    1. Find every dash (``_find_dashes``).
    2. Lines: repeatedly take the straight line through the most dashes whose
       own direction agrees with it, split it where the gap is larger than
       ``max_gap`` and keep chains that are long and filled enough.
    3. Circles: of the dashes left over, repeatedly take the circle through the
       most dash centres whose direction is tangent to it.
    Returns ``(lines (N,4), circles (M,3))``.
    """
    d = ed.dimension
    dashes = _find_dashes(ed, cfg)
    empty_lines, empty_circles = np.empty((0, 4), dtype=np.int32), np.empty((0, 3))
    if len(dashes) < 3:
        return empty_lines, empty_circles
    data = np.asarray(dashes, dtype=np.float64)
    cx, cy, length, width, theta = data.T
    elongated = length >= 1.8 * width
    # Blobs far thicker than the other strokes are dashes fused with something
    # crossing them; their direction means nothing, so they are not used.
    typical_width = float(np.median(width))
    fused = width > 2.2 * typical_width
    elongated &= ~fused
    count = len(data)
    min_length = max(6.0, _get(cfg, "min_line_length_pct", 10.0) / 100.0 * d)
    max_gap = max(2.0, _get(cfg, "max_gap_pct", 30.0) / 100.0 * d)
    min_duty = _get(cfg, "min_dash_fill_pct", 22.0) / 100.0
    free = ~fused
    lines = []
    line_members = []
    max_lines = int(_get(cfg, "max_lines", 200))

    # Any two dashes can start a line. A dash that is clearly elongated must also
    # point along the link; a dot (not elongated) has no direction to check.
    pair_i, pair_j = np.triu_indices(count, 1)
    usable = ~fused[pair_i] & ~fused[pair_j]
    pair_i, pair_j = pair_i[usable], pair_j[usable]
    link = np.arctan2(cy[pair_j] - cy[pair_i], cx[pair_j] - cx[pair_i])

    def axis_gap(a, b):
        return np.abs((a - b + math.pi / 2.0) % math.pi - math.pi / 2.0)

    agree = (~elongated[pair_i] | (axis_gap(link, theta[pair_i]) <= math.radians(7))) \
        & (~elongated[pair_j] | (axis_gap(link, theta[pair_j]) <= math.radians(7)))
    pair_i, pair_j, link = pair_i[agree], pair_j[agree], link[agree]
    picker = np.random.default_rng(0)

    for _ in range(max_lines):
        alive = free[pair_i] & free[pair_j]
        if not alive.any():
            break
        best, best_members, best_spread = 0, None, 0.0
        seeds = np.nonzero(alive)[0]
        if len(seeds) > 3000:  # many dots: a sample of the pairs is enough
            seeds = picker.choice(seeds, 3000, replace=False)
        for i, j, direction in zip(pair_i[seeds], pair_j[seeds], link[seeds]):
            ux, uy = math.cos(direction), math.sin(direction)
            offset = np.abs((cx - cx[i]) * -uy + (cy - cy[i]) * ux)
            near = free & (offset <= np.maximum(3.0, 0.5 * width))
            near &= ~elongated | (axis_gap(direction, theta) <= math.radians(15))
            members = int(near.sum())
            spread = float(offset[near].sum())
            if members > best or (members == best and spread < best_spread):
                best, best_members, best_spread = members, near.copy(), spread
        if best_members is None or best < 3:
            # a single long solid stroke is also a line
            single = np.nonzero(free & elongated & (length >= min_length))[0]
            if not len(single):
                break
            k = int(single[np.argmax(length[single])])
            ux, uy = math.cos(theta[k]), math.sin(theta[k])
            lines.append((cx[k] - ux * length[k] / 2, cy[k] - uy * length[k] / 2,
                          cx[k] + ux * length[k] / 2, cy[k] + uy * length[k] / 2))
            line_members.append(np.array([k]))
            free[k] = False
            continue
        # re-fit on the members and collect again: the pair that seeded the
        # search is slightly off, which matters over a long line
        for _ in range(3):
            index = np.nonzero(best_members)[0]
            points = np.column_stack((cx[index], cy[index])).astype(np.float32)
            vx, vy, x0, y0 = [float(v[0]) for v in cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)]
            offset = np.abs((cx - x0) * -vy + (cy - y0) * vx)
            direction = math.atan2(vy, vx)
            near = free & (offset <= np.maximum(3.0, 0.5 * width))
            near &= ~elongated | (axis_gap(direction, theta) <= math.radians(15))
            if int(near.sum()) <= int(best_members.sum()) or (near == best_members).all():
                break
            best_members = near
        index = np.nonzero(best_members)[0]
        points = np.column_stack((cx[index], cy[index])).astype(np.float32)
        vx, vy, x0, y0 = [float(v[0]) for v in cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)]
        along = (cx[index] - x0) * vx + (cy[index] - y0) * vy
        order = np.argsort(along)
        index, along = index[order], along[order]
        half = np.where(elongated[index], length[index], np.minimum(length[index], width[index])) / 2.0
        starts, ends = along - half, along + half
        # a chain breaks at a gap much larger than the gaps seen inside it
        inner = np.maximum(starts[1:] - ends[:-1], 0.0)
        typical = float(np.median(inner)) if len(inner) else 0.0
        split_gap = min(max_gap, max(8.0 * typical, 5.0 * float(np.median(half * 2.0)), 40.0))
        chain_start = 0
        for k in range(1, len(index) + 1):
            if k == len(index) or starts[k] - ends[k - 1] > split_gap:
                members = index[chain_start:k]
                s0, s1 = starts[chain_start], ends[k - 1]
                span = s1 - s0
                covered = float((ends[chain_start:k] - starts[chain_start:k]).sum())
                needed = 3 if elongated[members].any() else 5  # dots alone need more evidence
                if span >= min_length and covered / span >= min_duty and (len(members) >= needed or len(members) == 1):
                    lines.append((x0 + s0 * vx, y0 + s0 * vy, x0 + s1 * vx, y0 + s1 * vy))
                    line_members.append(members)
                chain_start = k
        free[index] = False

    # Dashes lying on an accepted line are explained; the rest may form circles.
    circles = []
    min_r = max(2.0, _get(cfg, "min_radius_pct", 1.5) / 100.0 * d)
    max_r = _get(cfg, "max_radius_pct", 50.0) / 100.0 * d
    min_cover = _get(cfg, "min_support_pct", 40.0) / 100.0
    rng = np.random.default_rng(1)
    for _ in range(int(_get(cfg, "max_circles", 60))):
        pool = np.nonzero(free)[0]
        if len(pool) < 5:
            break
        best, best_set, best_fit = 0, None, None
        for _try in range(600):
            a, b, c = rng.choice(pool, 3, replace=False)
            fit = _circle_through((cx[a], cy[a]), (cx[b], cy[b]), (cx[c], cy[c]))
            if fit is None or not (min_r <= fit[2] <= max_r):
                continue
            ccx, ccy, r = fit
            radius = np.hypot(cx - ccx, cy - ccy)
            tangent = np.arctan2(cy - ccy, cx - ccx) + math.pi / 2.0
            inside = free & (np.abs(radius - r) <= min(10.0, max(3.0, 0.04 * r)))
            inside &= ~elongated | (np.array([_axis_gap(t, a2) for t, a2 in zip(tangent, theta)]) <= math.radians(20))
            members = int(inside.sum())
            if members > best:
                best, best_set, best_fit = members, inside.copy(), fit
        if best < 5:
            break
        index = np.nonzero(best_set)[0]
        refined = _fit_circle(cx[index], cy[index]) or best_fit
        # the refined circle must still hold (almost) the same dashes
        again = free & (np.abs(np.hypot(cx - refined[0], cy - refined[1]) - refined[2])
                        <= max(3.0, 0.03 * refined[2]))
        if int((again & best_set).sum()) < 0.8 * len(index):
            continue
        angles = np.sort(np.mod(np.arctan2(cy[index] - refined[1], cx[index] - refined[0]), 2 * math.pi))
        gaps = np.diff(np.concatenate((angles, [angles[0] + 2 * math.pi])))
        if 1.0 - float(gaps.max()) / (2 * math.pi) >= min_cover or float(gaps.max()) < math.pi:
            # The dashes of a real dashed circle are alike and fill a fair share of
            # the rim, and the rim has far more edge evidence than nearby rings.
            # Random blobs in texture meet neither.
            lengths = length[index]
            alike = float(np.std(lengths)) <= 0.7 * float(np.mean(lengths))
            # ... and are spaced alike: the gaps between neighbouring dashes (the
            # one open stretch of an arc aside) do not wander
            spaced = np.sort(gaps)[:-1] if gaps.max() >= 1.5 * float(np.median(gaps)) else gaps
            alike &= len(spaced) < 4 or float(np.std(spaced)) <= 0.8 * float(np.mean(spaced))
            filled = float(np.sum(np.maximum(lengths, width[index]))) >= 0.15 * 2 * math.pi * refined[2]
            tol = max(1.6, 0.6 * ed.stroke_width() + 1.5)
            arc_cov = _arc_stats(ed, refined[0], refined[1], refined[2], tolerance=tol)[1]
            if alike and filled and _stands_out_from_rings(ed, refined[0], refined[1], refined[2],
                                                           arc_cov, tolerance=tol):
                circles.append(refined)
        free[index] = False

    if circles and lines:
        # A chain whose dashes all sit on circle rims (one circle, or a jump from
        # one rim to the next) is not a straight line.
        kept = []
        for line, members in zip(lines, line_members):
            on_rim = False
            if len(members) >= 2:
                near_rim = np.zeros(len(members), dtype=bool)
                for ccx, ccy, cr in circles:
                    dist = np.hypot(cx[members] - ccx, cy[members] - ccy)
                    near_rim |= np.abs(dist - cr) <= max(4.0, 0.05 * cr)
                on_rim = float(near_rim.mean()) >= 0.7
            if not on_rim:
                kept.append(line)
        lines = kept

    lines_array = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
    if len(lines_array):
        lines_array[:, (0, 2)] = np.clip(lines_array[:, (0, 2)], 0, ed.width - 1)
        lines_array[:, (1, 3)] = np.clip(lines_array[:, (1, 3)], 0, ed.height - 1)
        lines_array = np.rint(lines_array).astype(np.int32)
    return lines_array.reshape(-1, 4), np.asarray(circles, dtype=np.float64).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Circles (full, broken and partial arcs)
# ---------------------------------------------------------------------------


def _gradient_vote_candidates(ed, r_min, r_max, limit=80):
    """Circle centres by gradient-directed Hough voting (works for arcs and dashed rims).

    Each edge pixel votes along its gradient line for every radius in range;
    centres are accumulator peaks, radii the peak of the radial histogram.
    """
    if ed.count < 30:
        return []
    scale = 2.0
    r_min, r_max = max(2.0, float(r_min)), 1.2 * float(r_max)
    h, w = int(ed.height / scale) + 2, int(ed.width / scale) + 2
    xs, ys, ux, uy = ed.xs, ed.ys, ed.ux, ed.uy
    if ed.count > 15000:
        pick = np.random.default_rng(0).choice(ed.count, 15000, replace=False)
        xs, ys, ux, uy = xs[pick], ys[pick], ux[pick], uy[pick]
    acc = np.zeros(h * w, dtype=np.float32)
    for r in np.arange(r_min, r_max, 2.0):
        for sign in (1.0, -1.0):
            ix = ((xs + sign * ux * r) / scale).astype(np.int64)
            iy = ((ys + sign * uy * r) / scale).astype(np.int64)
            ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            acc += np.bincount(iy[ok] * w + ix[ok], minlength=h * w).astype(np.float32)
    acc = cv2.GaussianBlur(acc.reshape(h, w), (0, 0), 1.2)
    peak = float(acc.max())
    if peak < 6:
        return []
    maxima = (acc == cv2.dilate(acc, np.ones((5, 5), np.uint8))) & (acc >= max(6.0, 0.15 * peak))
    py, px = np.nonzero(maxima)
    order = np.argsort(-acc[py, px])[:limit]
    found = []
    for i in order:
        cx, cy = px[i] * scale, py[i] * scale
        dx, dy = ed.xs - cx, ed.ys - cy
        dist = np.hypot(dx, dy) + _EPS
        radial = np.abs(ed.ux * dx / dist + ed.uy * dy / dist)
        sel = (radial >= 0.9) & (dist >= r_min) & (dist <= r_max)
        if sel.sum() < 15:
            continue
        hist = np.bincount(dist[sel].astype(np.int64), minlength=int(r_max) + 2).astype(np.float32)
        hist = np.convolve(hist, np.ones(3, dtype=np.float32), mode="same")
        for _ in range(2):
            r = int(np.argmax(hist))
            if hist[r] < 12:
                break
            found.append((float(cx), float(cy), float(r)))
            hist[max(0, r - 4):r + 5] = 0
    return found


# The classic pass proposes hundreds of chance circles (and takes seconds) on frames
# with a dense edge map; the other voting passes cover those frames.
_CLASSIC_MAX_DENSITY = 0.02


def _circle_candidates(ed, min_r, max_r, fast=False):
    d = ed.dimension
    min_r, max_r = max(2, int(min_r)), int(max_r)
    min_dist = max(6.0, 0.03 * d)
    found = []
    smooth = ed.smooth
    runs = (
        (cv2.HOUGH_GRADIENT_ALT, dict(dp=1.5, param1=300, param2=0.80)),
        (cv2.HOUGH_GRADIENT_ALT, dict(dp=1.5, param1=300, param2=0.65)),
        (cv2.HOUGH_GRADIENT, dict(dp=1.0, param1=max(40.0, ed.high * 2.0), param2=16)),
    )
    # OpenCV's voting passes are slow on large frames, so they run on a half-size
    # copy; refinement on the full-size edge map restores precision.
    shrink = 0.5 if d >= 640 else 1.0
    scaled = smooth if shrink == 1.0 else cv2.resize(smooth, None, fx=shrink, fy=shrink,
                                                     interpolation=cv2.INTER_AREA)
    for method, kw in runs[:2]:
        try:
            out = cv2.HoughCircles(scaled, method, minDist=max(3.0, min_dist * shrink),
                                   minRadius=max(1, int(min_r * shrink)),
                                   maxRadius=max(2, int(max_r * shrink)), **kw)
        except cv2.error:
            out = None
        if out is not None:
            found.extend((float(x) / shrink, float(y) / shrink, float(r) / shrink)
                         for x, y, r in out.reshape(-1, 3)[:150])
    if not fast and ed.count <= _CLASSIC_MAX_DENSITY * ed.edges.size:
        # The classic voting pass is slow on large noisy images (it runs its own
        # Canny), so it works on a half-size copy; refinement restores precision.
        method, kw = runs[2]
        half = cv2.resize(smooth, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        try:
            out = cv2.HoughCircles(half, method, minDist=max(3.0, min_dist / 2.0),
                                   minRadius=max(1, min_r // 2), maxRadius=max(2, max_r // 2), **kw)
        except cv2.error:
            out = None
        if out is not None:
            found.extend((2.0 * float(x), 2.0 * float(y), 2.0 * float(r))
                         for x, y, r in out.reshape(-1, 3)[:150])
    found.extend(_gradient_vote_candidates(ed, min_r, max_r))
    return found


def _arc_stats(ed, cx, cy, r, samples=240, tolerance=None):
    angles = np.linspace(0.0, 2 * math.pi, samples, endpoint=False)
    nx, ny = np.cos(angles), np.sin(angles)
    # Outlines drawn with a thick stroke have edges on both sides of the circle:
    # allow about half a stroke width (grows with the radius, capped).
    if tolerance is None:
        tolerance = min(6.0, max(1.6, 0.045 * r))
    inside, supported = _supported_samples(ed, cx + r * nx, cy + r * ny, nx, ny,
                                           tol=tolerance, min_cos=0.94)
    visible = int(inside.sum())
    if visible == 0:
        return 0.0, 0.0, 0.0
    ratio = float(supported.sum()) / visible
    coverage = float(supported.mean())
    # longest supported arc after bridging gaps up to ~20 degrees (dashed rims)
    gap = 14
    ring = np.concatenate((supported, supported, supported)).astype(np.uint8)
    kernel = np.ones(2 * gap + 1, dtype=np.uint8)
    closed = cv2.erode(cv2.dilate(ring.reshape(1, -1), kernel.reshape(1, -1)),
                       kernel.reshape(1, -1)).ravel()
    closed = closed[samples:2 * samples].astype(bool) | supported
    doubled = np.concatenate((closed, closed))
    best = run = 0
    for flag in doubled:
        run = run + 1 if flag else 0
        best = max(best, run)
    return ratio, coverage, min(best, samples) / samples


def _stands_out_from_rings(ed, cx, cy, r, own_coverage, factor=2.0, floor=0.12, tolerance=None):
    """A real circle has far more edge evidence on its own rim than on rings of
    slightly different radius around the same centre. In texture every ring has
    about as much evidence as any other, so a "circle" there is chance."""
    step = max(8.0, 0.12 * r, 2.0 * ed.stroke_width() + 2.0)
    rings = []
    for offset in (-2.0 * step, -step, step, 2.0 * step):
        rr = r + offset
        if rr >= 3.0:
            rings.append(_arc_stats(ed, cx, cy, rr, samples=120, tolerance=tolerance)[1])
    if not rings:
        return True
    # median, not mean: one ring may coincide with a neighbouring real circle
    return own_coverage >= max(floor, factor * float(np.median(rings)))


def _rim_spread(ed, cx, cy, r, tolerance=None, samples=240):
    """How far (px, 10th to 90th percentile) the edge pixels on a circle's rim stray from the radius.

    A round object keeps its whole rim at one radius; a polygon fitted by a circle
    (an octagonal sign, a hexagon) touches it only at its corners or sides and
    leaves a regular, larger spread. Returns 0 when too little of the rim is seen.
    """
    angles = np.linspace(0.0, 2 * math.pi, samples, endpoint=False)
    nx, ny = np.cos(angles), np.sin(angles)
    if tolerance is None:
        tolerance = min(6.0, max(1.6, 0.045 * r))
    sx, sy = cx + r * nx, cy + r * ny
    inside, supported = _supported_samples(ed, sx, sy, nx, ny, tol=tolerance, min_cos=0.94)
    ok = inside & supported
    if int(ok.sum()) < 24:
        return 0.0
    _, labels = ed.nearest()
    px = np.rint(sx[ok]).astype(np.int64)
    py = np.rint(sy[ok]).astype(np.int64)
    index = np.clip(labels[py, px] - 1, 0, ed.count - 1)
    offset = np.hypot(ed.xs[index] - cx, ed.ys[index] - cy) - r
    low, high = np.percentile(offset, [10, 90])
    return float(high - low)


# A polygon seen as a circle strays by about 3 to 7 % of the radius; real circles stay
# within a pixel or two (and within about 1.5 % of the radius when large).
_POLYGON_RIM_PX = 3.0
_POLYGON_RIM_FRACTION = 0.03


def detect_circles(ed, mode="full", cfg=None, fast=False):
    """Circles via Hough voting, then verified on the edge map.

    mode: ``full`` (closed circles), ``broken`` (dashed rims) or ``partial``
    (arcs; occluded or cut by the frame).
    """
    support_default = {"full": 60.0, "broken": 40.0, "partial": 35.0}[mode]
    coverage_default = {"full": 55.0, "broken": 35.0, "partial": 25.0}[mode]
    ratio = _get(cfg, "min_support_pct", support_default) / 100.0
    coverage = _get(cfg, "min_arc_coverage_pct", coverage_default) / 100.0
    arc_default = {"full": 0.40, "broken": 0.12, "partial": 0.25}[mode]
    limits = dict(ratio=ratio, coverage=coverage, arc=min(arc_default, coverage), min_px=18)
    d = ed.dimension
    # A short arc of a tiny circle is just a curved bit of texture, so partial arcs
    # need a larger radius unless the user asks for small ones.
    min_r = max(2.0, _get(cfg, "min_radius_pct", 4.5 if mode == "partial" else 1.5) / 100.0 * d)
    max_r = _get(cfg, "max_radius_pct", 50.0) / 100.0 * d
    max_circles = int(_get(cfg, "max_circles", 60))
    accepted = []
    for cx, cy, r in _circle_candidates(ed, min_r, max_r, fast=fast):
        fit = _refine_circle(ed, cx, cy, r)
        if fit is None:
            continue
        cx, cy, r = fit
        # No circle, however much of it is visible, may be wider than the frame:
        # giant arcs that cut across the picture are texture, not objects.
        if not (min_r <= r <= max_r):
            continue
        ratio, coverage, arc = _arc_stats(ed, cx, cy, r)
        if ratio < limits["ratio"] or coverage < limits["coverage"] or arc < limits["arc"]:
            continue
        if coverage * 240 < limits["min_px"]:
            continue
        # A circle that merely fits the corners of a polygon (octagonal STOP sign,
        # hexagon) is not a circle.
        if mode == "full" and _rim_spread(ed, cx, cy, r) > max(_POLYGON_RIM_PX,
                                                                 _POLYGON_RIM_FRACTION * r):
            continue
        if mode == "partial":
            # An arc is only believable if it is long in absolute terms and its rim
            # has no equal on neighbouring rings: a short, weakly supported arc in
            # texture is chance, a real arc stands out by a large factor.
            if coverage * 2 * math.pi * r < 0.08 * d:
                continue
            if not _stands_out_from_rings(ed, cx, cy, r, coverage, factor=8.0, floor=0.2):
                continue
        elif not _stands_out_from_rings(ed, cx, cy, r, coverage):
            continue
        # Centre must stay near the frame for full circles.
        if mode != "partial" and not (-0.2 * r <= cx <= ed.width + 0.2 * r
                                      and -0.2 * r <= cy <= ed.height + 0.2 * r):
            continue
        # Rank by how many edge pixels the circle explains tightly: the true
        # circle owns more than any sub-arc or biased fit of the same pixels.
        dx, dy = ed.xs - cx, ed.ys - cy
        dist = np.hypot(dx, dy) + _EPS
        tight = (np.abs(dist - r) <= 2.0) & (np.abs(ed.ux * dx / dist + ed.uy * dy / dist) >= 0.9)
        accepted.append((float(tight.sum()), cx, cy, r))
    accepted.sort(reverse=True)
    result = []
    claimed = np.zeros(ed.count, dtype=bool)
    for score, cx, cy, r in accepted:
        if any(_duplicate_circle((cx, cy, r), kept) for kept in result):
            continue
        # Edge pixels this circle explains; a candidate that only re-explains
        # pixels already owned by a better circle is a sub-arc artefact.
        dx, dy = ed.xs - cx, ed.ys - cy
        dist = np.hypot(dx, dy) + _EPS
        owned = (np.abs(dist - r) <= 4.0) & (np.abs(ed.ux * dx / dist + ed.uy * dy / dist) >= 0.82)
        if owned.sum() == 0 or (owned & ~claimed).sum() < 0.7 * owned.sum():
            continue
        claimed |= owned
        result.append((cx, cy, r))
    return np.asarray(result[:max_circles], dtype=np.float64).reshape(-1, 3)


def _best_ring_centre(ed, cx, cy, r, drift, step=3.0, samples=240):
    """Best centre within ``drift`` pixels of (cx, cy) for a ring of radius ``r``.

    Returns ``(supported fraction, x, y)``; all the trial centres are scored in one go.
    """
    angles = np.linspace(0.0, 2 * math.pi, samples, endpoint=False)
    nx, ny = np.cos(angles), np.sin(angles)
    offsets = np.arange(-drift, drift + 0.01, step)
    gx, gy = np.meshgrid(offsets, offsets)
    ox, oy = gx.ravel(), gy.ravel()
    sx = (cx + ox)[:, None] + r * nx[None, :]
    sy = (cy + oy)[:, None] + r * ny[None, :]
    tolerance = min(6.0, max(1.6, 0.045 * r))
    inside, supported = _supported_samples(ed, sx.ravel(), sy.ravel(), np.tile(nx, len(ox)),
                                           np.tile(ny, len(ox)), tol=tolerance, min_cos=0.94)
    seen = inside.reshape(len(ox), samples).sum(axis=1)
    hits = supported.reshape(len(ox), samples).sum(axis=1)
    fraction = hits / np.maximum(seen, 1)
    k = int(np.argmax(fraction))
    return float(fraction[k]), float(cx + ox[k]), float(cy + oy[k])


def detect_concentric_circles(ed, circles, cfg=None):
    """Rings of an object made of rings (bearing, washer, hub) that share a centre.

    ``detect_circles`` keeps one circle per place, so the grooves and the bore of such an
    object are dropped as copies of the biggest ring. Once two circles with the same centre
    are found, the rest of the object is searched at that centre: every radius, the centre
    allowed to drift a little (the bore sits deeper, so it looks shifted), and a ring is kept
    where its rim is a clean closed circle.
    """
    circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3)
    if len(circles) < 2:
        return circles
    family = np.empty((0, 3))
    for a in circles:
        close = np.hypot(circles[:, 0] - a[0], circles[:, 1] - a[1]) <= 0.02 * np.maximum(a[2], circles[:, 2])
        if close.sum() > len(family):
            family = circles[close]
    if len(family) < 2:
        return circles
    d = ed.dimension
    big = max(c[2] for c in family)
    small = min(c[2] for c in family)
    cx0 = float(np.mean([c[0] for c in family]))
    cy0 = float(np.mean([c[1] for c in family]))
    min_r = max(8.0, _get(cfg, "min_radius_pct", 1.5) / 100.0 * d)
    max_r = min(_get(cfg, "max_radius_pct", 50.0) / 100.0 * d, 1.02 * big)
    max_circles = int(_get(cfg, "max_circles", 60))
    need = float(np.clip(_get(cfg, "min_support_pct", 66.0) / 100.0 + 0.06, 0.6, 0.9))
    profile = []
    r = min_r
    while r <= max_r:
        # rings between the found ones hardly move; the bore inside the smallest ring may
        drift = 0.1 * r if r < 0.9 * small else 0.02 * r + 2.0
        fraction, x, y = _best_ring_centre(ed, cx0, cy0, r, drift)
        profile.append((r, fraction, x, y))
        r += max(1.0, 0.004 * big)
    peaks = [p for i, p in enumerate(profile)
             if p[1] >= need and (i == 0 or p[1] >= profile[i - 1][1])
             and (i == len(profile) - 1 or p[1] > profile[i + 1][1])]
    peaks.sort(key=lambda p: -p[1])
    taken = [c[2] for c in family]
    found = [tuple(c) for c in circles]
    for r, _, x, y in peaks:
        if any(abs(r - t) < max(6.0, 0.04 * r) for t in taken):
            continue
        fit = _refine_circle(ed, x, y, r)
        if fit is None:
            continue
        fx, fy, fr = fit
        if abs(fr - r) > 0.03 * r or math.hypot(fx - x, fy - y) > 0.03 * r + 3.0:
            continue
        ratio, coverage, arc = _arc_stats(ed, fx, fy, fr)
        if ratio < need or arc < 0.8 or coverage * 240 < 18:
            continue
        if any(_same_ring((fx, fy, fr), k) for k in found):
            continue
        taken.append(r)
        found.append((fx, fy, fr))
    found.sort(key=lambda c: -c[2])
    return np.asarray(found[:max_circles], dtype=np.float64).reshape(-1, 3)


def _same_ring(a, b):
    big = max(a[2], b[2])
    return math.hypot(a[0] - b[0], a[1] - b[1]) < 0.03 * big + 3.0 and abs(a[2] - b[2]) < 0.03 * big + 3.0


# ---------------------------------------------------------------------------
# Road lane markings (painted lines on asphalt)
# ---------------------------------------------------------------------------
#
# Painted markings are looked for directly (a thin strip that is much brighter than
# the road around it, white or yellow, with smooth dark road on its sides), not in the
# edge map, so dashes and the pole, tree or sky edges around a road do not mix. A
# lane is one long strip or a chain of collinear dashes; a picture is a "road" only
# when at least two lanes meet at a common vanishing point ahead.


def paint_base(bgr):
    """The colour measures the paint search shares (brightness, saturation, warm tint, texture).

    Computed once per picture: the lane and crossing searches, and each stripe width,
    reuse them instead of measuring the picture again.
    """
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    bgr = np.ascontiguousarray(bgr[:, :, :3])
    b, g, r = (bgr[:, :, i].astype(np.int16) for i in range(3))
    value = np.maximum(np.maximum(b, g), r)
    low = np.minimum(np.minimum(b, g), r)
    sat = np.where(value > 0, (value - low) * 255 // np.maximum(value, 1), 0)
    smooth = cv2.GaussianBlur(value.astype(np.uint8), (0, 0), 0.8)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yellow_hue = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 110)
    warm = np.clip((r + g) // 2 - b, 0, 255).astype(np.uint8)
    vf = smooth.astype(np.float32)
    mean = cv2.blur(vf, (7, 7))
    texture = np.sqrt(np.maximum(cv2.blur(vf * vf, (7, 7)) - mean * mean, 0))
    # ``sat_raw`` is the saturation as the paint masks were tuned on it (16-bit arithmetic)
    return dict(value=value.astype(np.uint8), sat=sat.astype(np.uint8), sat_raw=sat, smooth=smooth,
                yellow=yellow_hue, warm=warm, texture=texture)


def _paint_mask(bgr, stripe_max, faint=False, base=None):
    """White or yellow paint: much brighter than its surroundings. Returns (mask, value, saturation, texture)."""
    base = base if base is not None else paint_base(bgr)
    value, sat, smooth = base["value"], base["sat_raw"], base["smooth"]
    k = int((0.8 if faint else 2.0) * stripe_max) | 1  # faint: also drop a wide pale band
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    top = smooth.astype(np.int16) - cv2.morphologyEx(smooth, cv2.MORPH_OPEN, kernel)
    if faint:
        # worn paint (a crossing that is mostly grey): a lower bar, then close the gaps in it
        white = (top >= 22) & (sat <= 60) & (smooth >= 120)
        white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    else:
        # the threshold follows the strongest paint in the frame, within sane bounds
        bar = float(np.clip(0.35 * float(np.percentile(top, 99.5)), 28, 70))
        white = (top >= bar) & (sat <= 60) & (smooth >= 150)
    warm = base["warm"]
    warm_top = warm.astype(np.int16) - cv2.morphologyEx(warm, cv2.MORPH_OPEN, kernel)
    mask = (white | (base["yellow"] & (warm_top >= 35))).astype(np.uint8)
    return mask, value, base["sat"], base["texture"]


def _paint_strips(mask, stripe_max, dim):
    """Connected paint pieces with centre, length, mean width and direction (from moments)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    strips = []
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 6 or area > 0.03 * mask.size:
            continue
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        py, px = np.nonzero(labels[y:y + bh, x:x + bw] == i)
        px = px.astype(np.float64) + x
        py = py.astype(np.float64) + y
        cx, cy = float(px.mean()), float(py.mean())
        values, vectors = np.linalg.eigh(np.cov(np.vstack((px - cx, py - cy))))
        length = math.sqrt(12.0 * max(values[1], 1e-9))
        width = max(1.0, math.sqrt(12.0 * max(values[0], 1e-9)))
        if length < 4.0 or width > stripe_max or length > 0.5 * dim:
            continue
        strips.append(dict(cx=cx, cy=cy, L=length, W=width,
                           th=math.atan2(vectors[1, 1], vectors[0, 1]),
                           elong=length >= max(7.0, 0.01 * dim) and length / width >= 2.0))
    return strips


def _long_paint_lines(mask, dim):
    """Long straight runs of paint, even when they touch other paint (a logo, a pile of gravel)."""
    found = cv2.HoughLinesP(mask * 255, 1, math.pi / 180, threshold=max(20, int(0.05 * dim)),
                            minLineLength=int(0.12 * dim), maxLineGap=max(3, int(0.01 * dim)))
    if found is None:
        return []
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    strips = []
    for x1, y1, x2, y2 in found.reshape(-1, 4)[:60]:
        length = math.hypot(x2 - x1, y2 - y1)
        steps = max(int(length), 2)
        xs = np.rint(np.linspace(x1, x2, steps)).astype(int)
        ys = np.rint(np.linspace(y1, y2, steps)).astype(int)
        inside = distance[ys, xs]
        if float((inside > 0).mean()) < 0.9:
            continue
        strips.append(dict(cx=(x1 + x2) / 2.0, cy=(y1 + y2) / 2.0, L=length,
                           W=max(1.0, 2.0 * float(np.median(inside))),
                           th=math.atan2(y2 - y1, x2 - x1), elong=True))
    return strips


def _road_sides(strip, value, sat, texture):
    """Share of samples beside a strip (left, right) that look like road: dark, grey, smooth.

    Each side is sampled close to the strip and further out: the rail of a guardrail or the
    edge of a wall has something else a little further away, a lane marking has road.
    """
    ux, uy = math.cos(strip["th"]), math.sin(strip["th"])
    nx, ny = -uy, ux
    near = strip["W"] / 2 + 2.0 + 0.8 * strip["W"]
    far = near + 2.5 * strip["W"] + 4.0
    height, width = value.shape
    along = np.linspace(-0.35, 0.35, 5)
    paint = []
    for t in along:
        ix, iy = int(round(strip["cx"] + ux * t * strip["L"])), int(round(strip["cy"] + uy * t * strip["L"]))
        if 0 <= ix < width and 0 <= iy < height:
            paint.append(int(value[iy, ix]))
    if not paint:
        return 0.0, 0.0
    paint_level = float(np.median(paint))
    hits = [[0, 0], [0, 0]]  # [side][near, far]
    for t in along:
        for side, sign in enumerate((-1, 1)):
            for k, offset in enumerate((near, far)):
                qx = int(round(strip["cx"] + ux * t * strip["L"] + sign * nx * offset))
                qy = int(round(strip["cy"] + uy * t * strip["L"] + sign * ny * offset))
                if (0 <= qx < width and 0 <= qy < height and sat[qy, qx] <= 85
                        and value[qy, qx] <= paint_level - 28 and value[qy, qx] <= 190
                        and texture[qy, qx] <= 12):
                    hits[side][k] += 1
    share = []
    for side in range(2):
        near_share, far_share = hits[side][0] / len(along), hits[side][1] / len(along)
        share.append(near_share if far_share >= 0.4 else 0.0)
    return share[0], share[1]


def _paint_colour_ok(strip, mask, sat):
    """Road paint is neutral white or saturated yellow; bluish-grey metal (a guardrail) is neither."""
    ux, uy = math.cos(strip["th"]), math.sin(strip["th"])
    height, width = mask.shape
    levels = []
    for t in np.linspace(-0.45, 0.45, 15):
        ix, iy = int(round(strip["cx"] + ux * t * strip["L"])), int(round(strip["cy"] + uy * t * strip["L"]))
        if 0 <= ix < width and 0 <= iy < height and mask[iy, ix]:
            levels.append(int(sat[iy, ix]))
    if not levels:
        return True
    typical = float(np.median(levels))
    return typical <= 26.0 or typical >= 100.0


def _fit_through(points):
    vx, vy, x0, y0 = cv2.fitLine(np.asarray(points, np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return float(vx), float(vy), float(x0), float(y0)


def _dash_chain_line(members, dim):
    """One lane line through a chain of dashes, or None when they do not look like road dashes."""
    centres = np.array([(c["cx"], c["cy"]) for c in members])
    vx, vy, x0, y0 = _fit_through(centres)
    if vy < 0:
        vx, vy = -vx, -vy
    along = (centres[:, 0] - x0) * vx + (centres[:, 1] - y0) * vy
    order = np.argsort(along)
    members = [members[k] for k in order]
    along = along[order]
    half = np.array([c["L"] for c in members]) / 2.0
    lo, hi = float((along - half).min()), float((along + half).max())
    if hi - lo < 0.06 * dim:
        return None
    gaps = (along[1:] - half[1:]) - (along[:-1] + half[:-1])
    # dashes and gaps shrink together in perspective: gap / dash length stays alike
    ratio = np.maximum(gaps, 0.5) / (half[1:] + half[:-1])
    typical = float(np.median(ratio))
    if typical < 0.25 or float((np.abs(ratio - typical) <= 0.6 * typical + 0.5).mean()) < 0.6:
        return None
    return dict(a=(x0 + lo * vx, y0 + lo * vy), b=(x0 + hi * vx, y0 + hi * vy),
                n=len(members), solid=False, span=hi - lo, members=members, along=along)


def _chain_with_next_dash(chain, lane, dim):
    """The dashed lane ``chain`` with one more dash, when ``lane`` is a dash that carries it on.

    The nearest dash of a lane is long (it is close to the camera), so it is found as a strip of
    its own and lies on the same line as the chain of the dashes behind it. It is a dash of that
    lane, not a copy of it, when it does not overlap the chain and the gap and length it adds
    keep the pace of the dashes (they shrink together in perspective). Otherwise None.
    """
    if chain["solid"] or not chain.get("members") or not lane["solid"] or lane.get("strip") is None:
        return None
    strip = lane["strip"]
    (ax, ay), (bx, by) = chain["a"], chain["b"]
    length = math.hypot(bx - ax, by - ay)
    if length < 1.0:
        return None
    ux, uy = (bx - ax) / length, (by - ay) / length
    centre = (strip["cx"] - ax) * ux + (strip["cy"] - ay) * uy
    lo, hi = centre - strip["L"] / 2.0, centre + strip["L"] / 2.0
    if min(length, hi) - max(0.0, lo) > 0.25 * strip["L"]:
        return None  # it lies on the chain: a copy of one of its dashes
    return _dash_chain_line(list(chain["members"]) + [strip], dim)


def _dash_chains(pool, dim, rng, min_members=3, min_slope_deg=12.0):
    """Collinear dashes: candidate lines through pairs of strips, best-supported first."""
    n = len(pool)
    if n < min_members:
        return []
    cx = np.array([c["cx"] for c in pool])
    cy = np.array([c["cy"] for c in pool])
    width = np.array([c["W"] for c in pool])
    theta = np.array([c["th"] for c in pool])
    oriented = np.array([c["elong"] or (c["L"] / c["W"] >= 1.3 and c["L"] >= 10) for c in pool])
    tolerance = np.maximum(3.0, 0.6 * width + 1.5)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > 6000:
        pairs = [pairs[k] for k in rng.choice(len(pairs), 6000, replace=False)]
    candidates, seen = [], set()
    for i, j in pairs:
        dx, dy = cx[j] - cx[i], cy[j] - cy[i]
        gap = math.hypot(dx, dy)
        if gap < 6 or gap > 0.5 * dim:
            continue
        ux, uy = dx / gap, dy / gap
        if abs(uy) < math.sin(math.radians(min_slope_deg)):  # a row of stripes, not a lane
            continue
        lateral = np.abs((cx - cx[i]) * uy - (cy - cy[i]) * ux)
        turn = np.abs(((theta - math.atan2(uy, ux) + math.pi / 2) % math.pi) - math.pi / 2)
        inside = (lateral <= tolerance) & (~oriented | (turn <= math.radians(18)))
        if inside.sum() < min_members:
            continue
        key = tuple(np.nonzero(inside)[0])
        if key not in seen:
            seen.add(key)
            candidates.append(key)
    candidates.sort(key=lambda k: -len(k))
    used = np.zeros(n, dtype=bool)
    lines = []
    for key in candidates:
        members = [m for m in key if not used[m]]
        if len(members) < min_members:
            continue
        line = _dash_chain_line([pool[m] for m in members], dim)
        if line is not None:
            used[members] = True
            lines.append(line)
    return lines


def _meeting_lanes(lines, width, height, dim):
    """Lanes of a road meet at one point ahead of them. Returns the lines that share it."""
    segments = []
    for line in lines:
        ax, ay = line["a"]
        bx, by = line["b"]
        segments.append((ax, ay, bx, by) if ay <= by else (bx, by, ax, ay))
    best = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            ax, ay, bx, by = segments[i]
            cx, cy, dx, dy = segments[j]
            u1, u2 = (bx - ax, by - ay), (dx - cx, dy - cy)
            den = u1[0] * u2[1] - u1[1] * u2[0]
            if abs(den) < math.sin(math.radians(4)) * math.hypot(*u1) * math.hypot(*u2):
                continue
            t = ((cx - ax) * u2[1] - (cy - ay) * u2[0]) / den
            px, py = ax + t * u1[0], ay + t * u1[1]
            if not (-0.5 * width <= px <= 1.5 * width and -0.6 * height <= py <= 0.65 * height):
                continue
            sharing = []
            for k, (x1, y1, x2, y2) in enumerate(segments):
                dist = abs((px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)) / max(math.hypot(x2 - x1, y2 - y1), 1e-9)
                if dist <= 0.04 * dim and py <= y1 + 0.03 * height:
                    sharing.append(k)
            if len(sharing) > len(best):
                best = sharing
    return [lines[k] for k in best] if len(best) >= 2 else []


def _segments_cross(p, q):
    """True when the two lane segments (dicts with ``a`` and ``b``) cross each other."""
    (ax, ay), (bx, by) = p["a"], p["b"]
    (cx, cy), (dx, dy) = q["a"], q["b"]
    den = (bx - ax) * (dy - cy) - (by - ay) * (dx - cx)
    if abs(den) < 1e-9:
        return False
    t = ((cx - ax) * (dy - cy) - (cy - ay) * (dx - cx)) / den
    u = ((cx - ax) * (by - ay) - (cy - ay) * (bx - ax)) / den
    return 0.02 <= t <= 0.98 and 0.02 <= u <= 0.98


def _centre_on_paint(lane, mask, dim):
    """Move a solid lane onto the middle of the paint strip it follows.

    The strip a lane was measured from can be a wedge (a wide line seen in perspective), and
    then the line measured from the whole blob leans towards one edge. Here the paint is read
    again across the line, bit by bit along it: the middle of the strip in each bit is a point
    of the true centre line, and a straight line is fitted through those points.
    """
    height, width = mask.shape
    (ax, ay), (bx, by) = lane["a"], lane["b"]
    length = math.hypot(bx - ax, by - ay)
    if length < 8.0:
        return lane
    ux, uy = (bx - ax) / length, (by - ay) / length
    nx, ny = -uy, ux
    band = max(6.0, 0.03 * dim)
    x0, x1 = int(max(0, min(ax, bx) - band)), int(min(width, max(ax, bx) + band + 1))
    y0, y1 = int(max(0, min(ay, by) - band)), int(min(height, max(ay, by) + band + 1))
    if x1 <= x0 or y1 <= y0:
        return lane
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if len(xs) < 20:
        return lane
    xs, ys = xs + x0 - ax, ys + y0 - ay
    along, across = xs * ux + ys * uy, xs * nx + ys * ny
    keep = (np.abs(across) <= band) & (along >= 0.0) & (along <= length)
    along, across = along[keep], across[keep]
    step = max(3.0, 0.008 * dim)
    bins = np.minimum((along / step).astype(int), int(length / step))
    ts, ds, ws, widths, los, his = [], [], [], [], [], []
    for b in np.unique(bins):
        sel = bins == b
        d = np.sort(across[sel])
        # the run of paint that holds the pixel nearest the line (gaps over 2 px split runs)
        cuts = np.nonzero(np.diff(d) > 2.0)[0] + 1
        runs = np.split(d, cuts)
        run = min(runs, key=lambda r: 0.0 if r[0] <= 0.0 <= r[-1] else min(abs(r[0]), abs(r[-1])))
        if len(run) < 3:
            continue
        ts.append(float(along[sel].mean()))
        ds.append(0.5 * float(run[0] + run[-1]))
        ws.append(float(len(run)))
        widths.append(float(run[-1] - run[0] + 1))
        los.append(float(run[0]) - 0.5)
        his.append(float(run[-1]) + 0.5)
    if len(ts) < 4 or (max(ts) - min(ts)) < 0.5 * length:
        return lane
    ts, ds, ws, widths, los, his = map(np.array, (ts, ds, ws, widths, los, his))
    use = np.ones(len(ts), dtype=bool)
    for _ in range(3):
        if use.sum() < 4:
            return lane
        q, p = np.polyfit(ts[use], ds[use], 1, w=np.sqrt(ws[use]))
        use = np.abs(ds - (p + q * ts)) <= np.maximum(2.0, 0.25 * widths)
    if use.sum() < 4 or (ts[use].max() - ts[use].min()) < 0.5 * length:
        return lane
    shift_a, shift_b = p, p + q * length
    if max(abs(shift_a), abs(shift_b)) > band:
        return lane
    lane = dict(lane)
    lane["a"] = (ax + nx * shift_a, ay + ny * shift_a)
    lane["b"] = (bx + nx * shift_b, by + ny * shift_b)
    # the two edges of the strip, and how wide it is at its near end (it is a wedge)
    edges = []
    for side in (los, his):
        q_e, p_e = np.polyfit(ts[use], side[use], 1, w=np.sqrt(ws[use]))
        edges.append(dict(a=(ax + nx * p_e, ay + ny * p_e),
                          b=(bx + nx * (p_e + q_e * length), by + ny * (p_e + q_e * length)),
                          n=1, solid=True, span=lane["span"]))
    q_w, p_w = np.polyfit(ts[use], (his - los)[use], 1, w=np.sqrt(ws[use]))
    lane["edges"] = edges
    lane["width"] = float(max(p_w, p_w + q_w * length))
    return lane


def _vanishing_point(lanes):
    """The point closest to all lanes (least squares), where a road's lanes meet."""
    rows, rhs = [], []
    for lane in lanes:
        ax, ay = lane["a"]
        bx, by = lane["b"]
        length = math.hypot(bx - ax, by - ay)
        if length < 1e-6:
            continue
        nx, ny = -(by - ay) / length, (bx - ax) / length
        weight = math.sqrt(length)
        rows.append((nx * weight, ny * weight))
        rhs.append((nx * ax + ny * ay) * weight)
    if len(rows) < 2:
        return None
    solution, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return float(solution[0]), float(solution[1])


def _edges_toward_vanishing_point(strips, road, dim, height):
    """Long strips of paint that the road sides test only half saw, kept when they run to the
    meeting point of the lanes (a thin edge line in a small or blurred picture has little
    clear road beside it, but it still lies on a ray from the meeting point)."""
    vp = _vanishing_point(road)
    if vp is None:
        return []
    vx, vy = vp
    found = []
    for strip in sorted(strips, key=lambda c: -c["L"]):
        ux, uy = math.cos(strip["th"]), math.sin(strip["th"])
        if abs(uy) < math.sin(math.radians(12.0)):
            continue
        if abs((vx - strip["cx"]) * uy - (vy - strip["cy"]) * ux) > 0.025 * dim:
            continue
        a = (strip["cx"] - ux * strip["L"] / 2, strip["cy"] - uy * strip["L"] / 2)
        b = (strip["cx"] + ux * strip["L"] / 2, strip["cy"] + uy * strip["L"] / 2)
        if max(a[1], b[1]) < 0.65 * height or min(a[1], b[1]) < vy - 0.02 * height:
            continue
        lane = dict(a=a, b=b, n=1, solid=True, span=strip["L"])
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        duplicate = False
        for other in list(road) + found:
            (kx, ky), (lx, ly) = other["a"], other["b"]
            kangle = math.atan2(ly - ky, lx - kx)
            lateral = abs((strip["cx"] - kx) * math.sin(kangle) - (strip["cy"] - ky) * math.cos(kangle))
            if _axis_turn(angle, kangle) < math.radians(6.0) and lateral < 0.02 * dim:
                duplicate = True
                break
        if not duplicate:
            found.append(lane)
    return found


def _dashes_toward_vanishing_point(strips, road, mask, dim, height):
    """Dashed lanes the road sides test missed, found by where the lanes of the road meet.

    A dash that lies next to another marking (the dashed half of a double centre line) has
    road on one side only, so it is not taken as a dash of a lane by itself. Once the lanes
    of the road are known their meeting point is known, and every lane of that road runs
    through it: small bright strips of paint that point at it and sit one behind the other
    on a ray from it are the dashes of one more lane.
    """
    vp = _vanishing_point(road)
    if vp is None:
        return []
    vx, vy = vp
    pool = []
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    for strip in strips:
        dx, dy = strip["cx"] - vx, strip["cy"] - vy
        if dy < 0.04 * height or strip["L"] < 6.0 or not (strip["elong"] or strip["L"] >= 1.5 * strip["W"]):
            continue
        # a dash stands alone; a piece of a letter or an arrow belongs to a larger patch of paint
        label = labels[min(max(int(round(strip["cy"])), 0), labels.shape[0] - 1),
                       min(max(int(round(strip["cx"])), 0), labels.shape[1] - 1)]
        if label == 0 or stats[label, cv2.CC_STAT_AREA] > 2.2 * strip["L"] * strip["W"] + 10.0:
            continue
        axis = math.atan2(dy, dx)
        tolerance = math.radians(12.0 if strip["L"] >= 20.0 else 25.0)
        if _axis_turn(strip["th"], axis) > tolerance:
            continue
        bearing = math.degrees(math.atan2(dx, dy))
        # not on a lane that is already there
        if any(abs(bearing - math.degrees(math.atan2((l["a"][0] + l["b"][0]) / 2 - vx,
                                                    (l["a"][1] + l["b"][1]) / 2 - vy))) < 1.5 for l in road):
            continue
        pool.append((bearing, math.hypot(dx, dy), strip))
    pool.sort(key=lambda item: item[0])
    found, i = [], 0
    while i < len(pool):
        j = i + 1
        while j < len(pool) and pool[j][0] - pool[i][0] <= 1.5:
            j += 1
        group = pool[i:j]
        i = j
        if len(group) < 2:
            continue
        reach = sorted(g[1] for g in group)
        total = sum(g[2]["L"] for g in group)
        # one behind the other (not side by side) and enough paint to be a lane
        if reach[-1] - reach[0] < 0.04 * dim or total < 0.04 * dim:
            continue
        bearing = float(np.average([g[0] for g in group], weights=[g[2]["L"] for g in group]))
        ux, uy = math.sin(math.radians(bearing)), math.cos(math.radians(bearing))
        # the dashes of a lane lie on one straight ray from the meeting point
        group = [g for g in group if abs((g[2]["cx"] - vx) * uy - (g[2]["cy"] - vy) * ux) <= max(3.0, 0.7 * g[2]["W"])]
        if len(group) < 2:
            continue
        reach = sorted(g[1] for g in group)
        total = sum(g[2]["L"] for g in group)
        if reach[-1] - reach[0] < 0.04 * dim or total < 0.04 * dim:
            continue
        near = min(g[1] - g[2]["L"] / 2 for g in group)
        far = max(g[1] + g[2]["L"] / 2 for g in group)
        found.append(dict(a=(vx + ux * near, vy + uy * near), b=(vx + ux * far, vy + uy * far),
                          n=len(group), solid=False, span=far - near))
    return found


def _paint_runs(near, x, y, nx, ny, reach):
    """Runs of paint along the normal (nx, ny) through (x, y): [(first, last)] offsets in pixels."""
    height, width = near.shape
    t = np.arange(-reach, reach + 1.0)
    xs = np.rint(x + nx * t).astype(int)
    ys = np.rint(y + ny * t).astype(int)
    ok = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    hit = np.zeros(len(t), dtype=np.int8)
    hit[ok] = near[ys[ok], xs[ok]] > 0
    if not hit.any():
        return []
    edge = np.diff(np.concatenate(([0], hit, [0])))
    first, last = np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0] - 1
    return [(float(t[a]), float(t[b])) for a, b in zip(first, last)]


def _path_coverage(near, p, q):
    """Share of the straight path p -> q that lies on paint."""
    height, width = near.shape
    count = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1])))
    xs = np.rint(np.linspace(p[0], q[0], count)).astype(int)
    ys = np.rint(np.linspace(p[1], q[1], count)).astype(int)
    ok = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    return float((near[ys[ok], xs[ok]] > 0).sum()) / count


def _follow_solid_paint(lane, near, dim, top):
    """The way a solid lane goes on beyond its far end, following the paint round a bend.

    The lane found first is one straight line, but a road bends away in the distance and the
    paint then leaves that line. From the far end the paint is felt for a short step ahead in
    a fan of directions: the direction that stays on paint (the straightest one when several
    do) is the next stretch of the lane, and the next fan opens round the new direction.
    Wide paint (a car, a sign) and gaps longer than a couple of steps end the search.
    """
    (ax, ay), (bx, by) = lane["a"], lane["b"]
    far, tail = ((ax, ay), (bx, by)) if ay <= by else ((bx, by), (ax, ay))
    if math.hypot(far[0] - tail[0], far[1] - tail[1]) < 0.06 * dim:
        return []
    start = math.atan2(far[1] - tail[1], far[0] - tail[0])
    step = max(8.0, 0.016 * dim)
    # how thick the paint of this lane is where it ends (a line is thinnest far away)
    runs = _paint_runs(near, far[0], far[1], -math.sin(start), math.cos(start), 6)
    thickness = min([b - a + 1.0 for a, b in runs] or [3.0])
    widest = max(9.0, 3.0 * thickness + 4.0)
    fan = np.array(sorted(range(-15, 16, 3), key=abs), dtype=np.float64)
    height, width = near.shape

    def snap(point, heading, reach):
        """Move the point across the lane onto the middle of the paint strip nearest to it."""
        normal = (-math.sin(heading), math.cos(heading))
        runs = [r for r in _paint_runs(near, point[0], point[1], normal[0], normal[1], reach)
                if r[1] - r[0] + 1.0 <= widest]
        if not runs:
            return None
        a, b = min(runs, key=lambda r: 0.0 if r[0] <= 0.0 <= r[1] else min(abs(r[0]), abs(r[1])))
        centre = 0.5 * (a + b)
        return (point[0] + normal[0] * centre, point[1] + normal[1] * centre)

    def crowded(q):
        """True where paint fills the surroundings (a car, a sign): a lane is a thin strip."""
        qx, qy = int(round(q[0])), int(round(q[1]))
        if not (0 <= qx < width and 0 <= qy < height):
            return True
        return float(np.count_nonzero(near[max(0, qy - 5):qy + 6, max(0, qx - 5):qx + 6])) > \
            0.5 * (min(qy + 6, height) - max(0, qy - 5)) * (min(qx + 6, width) - max(0, qx - 5))

    point = snap(far, start, 14) or far
    heading, found = start, []
    samples = np.arange(1, int(step) + 1, dtype=np.float64)
    for _ in range(int(0.5 * dim / step)):
        # how much of a short way ahead lies on paint, for every direction of the fan at once
        angles = heading + np.radians(fan)
        ahead = np.sin(angles) <= -math.sin(math.radians(8.0))
        xs = np.rint(point[0] + np.cos(angles)[:, None] * samples[None, :]).astype(int)
        ys = np.rint(point[1] + np.sin(angles)[:, None] * samples[None, :]).astype(int)
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        cover = np.where(inside, near[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)] > 0, False).mean(axis=1)
        best = None
        for k in range(len(fan)):
            if not ahead[k] or cover[k] < 0.72:
                continue
            q = (point[0] + math.cos(angles[k]) * step, point[1] + math.sin(angles[k]) * step)
            if q[1] < top or crowded(q):
                continue
            if best is None or cover[k] > best[0] + 0.05:
                best = (float(cover[k]), float(angles[k]), q)
        if best is None:
            # a gap in the paint (a post, a worn bit): straight over it, if there is paint on the far side
            for k in range(len(fan)):
                if abs(fan[k]) > 6 or not ahead[k]:
                    continue
                q = (point[0] + math.cos(angles[k]) * step * 2, point[1] + math.sin(angles[k]) * step * 2)
                landed = snap(q, float(angles[k]), 3)
                if q[1] >= top and landed is not None and not crowded(q):
                    best = (0.0, float(angles[k]), landed)
                    break
        if best is None:
            break
        _, th, q = best
        q = snap(q, th, 3) or q
        turn = math.atan2(q[1] - point[1], q[0] - point[0])
        if abs((turn - start + math.pi) % (2 * math.pi) - math.pi) > math.radians(40.0):
            break
        found.append(q)
        point, heading = q, turn
    return found if len(found) >= 2 else []


def _simplify_path(points, tolerance):
    """Fewest corners that keep a path within ``tolerance`` of it (Douglas-Peucker)."""
    if len(points) <= 2:
        return list(points)
    (x0, y0), (x1, y1) = points[0], points[-1]
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1e-9:
        deviation = [math.hypot(px - x0, py - y0) for px, py in points[1:-1]]
    else:
        deviation = [abs((px - x0) * (y1 - y0) - (py - y0) * (x1 - x0)) / length for px, py in points[1:-1]]
    worst = int(np.argmax(deviation)) + 1
    if deviation[worst - 1] <= tolerance:
        return [points[0], points[-1]]
    return _simplify_path(points[:worst + 1], tolerance)[:-1] + _simplify_path(points[worst:], tolerance)


def _follow_dashes(lane, pool, dim, top):
    """The way a dashed lane goes on beyond its far dash: the next dashes ahead, one by one.

    A dash that lies ahead of the last one (inside a narrow cone round the way the lane points,
    no farther than about two dash spacings) is the next of the chain, and the way turns
    towards it.
    """
    (ax, ay), (bx, by) = lane["a"], lane["b"]
    far, tail = ((ax, ay), (bx, by)) if ay <= by else ((bx, by), (ax, ay))
    heading = math.atan2(far[1] - tail[1], far[0] - tail[0])
    start = heading
    members = sorted(lane.get("members") or [], key=lambda m: m["cy"])
    if len(members) >= 2:
        pitch = math.hypot(members[0]["cx"] - members[1]["cx"], members[0]["cy"] - members[1]["cy"])
        # the way the far dashes point (the lane may already be bending there)
        heading = math.atan2(members[0]["cy"] - members[1]["cy"], members[0]["cx"] - members[1]["cx"])
    else:
        pitch = lane.get("span", 0.0) / max(lane.get("n", 3), 3)
    reach = max(1.9 * pitch, 0.012 * dim)
    point, found, used, last = far, [], set(), None
    for _ in range(40):
        ux, uy = math.cos(heading), math.sin(heading)
        best, best_key = None, None
        for k, dash in enumerate(pool):
            if k in used:
                continue
            dx, dy = dash["cx"] - point[0], dash["cy"] - point[1]
            r = math.hypot(dx, dy)
            along = dx * ux + dy * uy
            if r < 3.0 or r > reach or along <= 0.3 * dash["L"]:
                continue
            lateral = abs(dx * uy - dy * ux)
            if lateral > max(2.5, 0.3 * r):
                continue
            if dash["L"] >= 10.0 and _axis_turn(dash["th"], math.atan2(dy, dx)) > math.radians(28.0):
                continue
            key = along + 2.0 * lateral
            if best is None or key < best_key:
                best, best_key = k, key
        if best is None:
            break
        dash = pool[best]
        used.add(best)
        turn = math.atan2(dash["cy"] - point[1], dash["cx"] - point[0])
        if abs((turn - start + math.pi) % (2 * math.pi) - math.pi) > math.radians(45.0) or dash["cy"] < top:
            break
        reach = max(1.9 * math.hypot(dash["cx"] - point[0], dash["cy"] - point[1]), 0.012 * dim)
        heading = math.atan2(math.sin(heading) + math.sin(turn), math.cos(heading) + math.cos(turn))
        point = (dash["cx"], dash["cy"])
        found.append(point)
        last = dash
    if found:
        # end on the far tip of the last dash, not on its middle
        ux, uy = math.cos(heading), math.sin(heading)
        found[-1] = (found[-1][0] + ux * last["L"] / 2.0, found[-1][1] + uy * last["L"] / 2.0)
    return found


def _follow_bends(road, mask, strips, dim, top, stripe_max, floor=0.0):
    """Let each lane of the road go on round a bend (see ``_follow_solid_paint`` and ``_follow_dashes``).

    A lane that goes on in the same direction just gets longer. One that turns keeps its straight
    part and gets the bent part as ``trail`` (corner points, from its far end outwards). A bent part
    that cuts through another lane is dropped: the lanes of a road never cross.
    """
    near = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    pool = None
    tolerance = max(2.0, 0.003 * dim)
    bend = max(4.0, 0.012 * dim)
    out = []
    for lane in road:
        lane = dict(lane)
        (ax, ay), (bx, by) = lane["a"], lane["b"]
        far, tail = ((ax, ay), (bx, by)) if ay <= by else ((bx, by), (ax, ay))
        if lane["solid"]:
            trail = _follow_solid_paint(lane, near, dim, top)
        else:
            if pool is None:
                _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
                pool = []
                for strip in strips:
                    if strip["L"] >= 0.12 * dim or strip["L"] < 3.0 or strip["W"] > stripe_max \
                            or strip["L"] < 1.15 * strip["W"] \
                            or not (strip.get("both") or strip.get("side", 0.0) >= 0.4):
                        continue
                    label = labels[min(max(int(round(strip["cy"])), 0), labels.shape[0] - 1),
                                   min(max(int(round(strip["cx"])), 0), labels.shape[1] - 1)]
                    if label != 0 and stats[label, cv2.CC_STAT_AREA] <= 2.2 * strip["L"] * strip["W"] + 10.0:
                        pool.append(strip)
            trail = _follow_dashes(lane, pool, dim, top)
        if trail:
            path = _simplify_path([far] + trail, tolerance)
            length = math.hypot(far[0] - tail[0], far[1] - tail[1])
            ux, uy = (far[0] - tail[0]) / length, (far[1] - tail[1]) / length
            # a few pixels off the straight way on is the same lane, not a bend
            reach_off = bend if lane["solid"] else tolerance
            straight = all(abs((px - far[0]) * uy - (py - far[1]) * ux) <= reach_off for px, py in trail)
            lane["a"], lane["b"] = far, tail
            if straight:
                # the same lane, longer: its own line, up to as far as the paint was followed
                # (not above ``floor``, just under the point the lanes of the road meet)
                reach = (far[1] - max(trail[-1][1], floor)) / -uy if uy < -1e-6 else 0.0
                if reach > 0.0:
                    lane["a"] = (far[0] + ux * reach, far[1] + uy * reach)
            else:
                lane["trail"] = path[1:]
        out.append(lane)
    for i, lane in enumerate(out):
        if not lane.get("trail"):
            continue
        pieces = list(zip([lane["a"]] + lane["trail"][:-1], lane["trail"]))
        for k, other in enumerate(out):
            if k == i:
                continue
            walk = [dict(a=other["a"], b=other["b"])] + \
                [dict(a=p, b=q) for p, q in zip([other["a"]] + other.get("trail", [])[:-1], other.get("trail", []))]
            if any(_segments_cross(dict(a=p, b=q), w) for p, q in pieces for w in walk):
                lane["trail"] = []
                break
    return out


def _extend_to_border(lanes, width, height, dim):
    """Run a solid lane on, down to the bottom (or the side) of the picture.

    The paint of a lane near the camera is wide and bright and is cut away with the rest of
    the wide paint (letters, arrows), so the lane may stop a little above the bottom edge
    although it goes on to it.
    """
    out = []
    for lane in lanes:
        (ax, ay), (bx, by) = lane["a"], lane["b"]
        far, near = ((ax, ay), (bx, by)) if ay <= by else ((bx, by), (ax, ay))
        dy = near[1] - far[1]
        if lane["solid"] and dy > 1e-6 and near[1] < height - 2:
            slope = (near[0] - far[0]) / dy
            t_bottom = height - 1 - near[1]
            reach = t_bottom
            if abs(slope) > 1e-6:
                edge = (-1.0 if slope < 0 else width) - near[0]
                reach = min(reach, edge / slope) if edge / slope > 0 else reach
            reach = max(reach, 0.0)
            if math.hypot(slope * reach, reach) <= 0.2 * dim:
                near = (near[0] + slope * reach, near[1] + reach)
        lane = dict(lane)
        lane["a"], lane["b"] = far, near
        out.append(lane)
    return out


def _dash_cut_by_border(lanes, strips, mask, value, sat, texture, width, height, dim):
    """Carry a dashed lane down to the dash that the bottom of the picture cuts off.

    The dash nearest to the camera is cut by the bottom edge, so its length is not its own and
    it fails the pace test of the chain (and a cut piece has no road below it to look at). It
    is the next dash of the lane when it lies on the lane's line, points along it, and begins
    a gap's length behind the last dash.
    """
    out = []
    for lane in lanes:
        (ax, ay), (bx, by) = lane["a"], lane["b"]
        far, near = ((ax, ay), (bx, by)) if ay <= by else ((bx, by), (ax, ay))
        length = math.hypot(near[0] - far[0], near[1] - far[1])
        if lane["solid"] or length < 1.0 or near[1] >= height - 2:
            out.append(lane)
            continue
        ux, uy = (near[0] - far[0]) / length, (near[1] - far[1]) / length
        members = lane.get("members") or []
        last = max(members, key=lambda m: m["cy"])["L"] if members else 0.08 * dim
        axis = math.atan2(uy, ux)
        best = None
        for strip in strips:
            half = abs(math.sin(strip["th"])) * strip["L"] / 2.0
            if strip["cy"] + half < height - 3 or strip["L"] < 8.0 or strip["cy"] <= near[1]:
                continue
            across = abs((strip["cx"] - far[0]) * uy - (strip["cy"] - far[1]) * ux)
            if across > max(3.0, 0.7 * strip["W"]) or _axis_turn(strip["th"], axis) > math.radians(18.0):
                continue
            start = (strip["cx"] - far[0]) * ux + (strip["cy"] - far[1]) * uy - strip["L"] / 2.0
            gap = start - length
            if gap < -0.25 * strip["L"] or gap > 1.2 * last:
                continue
            if not _paint_colour_ok(strip, mask, sat) or max(_road_sides(strip, value, sat, texture)) < 0.6:
                continue
            if best is None or gap < best[0]:
                best = (gap, strip)
        if best is not None:
            strip = best[1]
            reach = (strip["cx"] - far[0]) * ux + (strip["cy"] - far[1]) * uy + strip["L"] / 2.0
            reach = min(reach, (height - 1 - far[1]) / uy) if uy > 1e-6 else reach
            lane = dict(lane)
            lane["a"], lane["b"] = far, (far[0] + ux * reach, far[1] + uy * reach)
            lane["span"] = reach
        out.append(lane)
    return out


def _extend_to_horizon(lanes, width, height, vp=None):
    """Run each solid lane on, along its own direction, up to just below the point where the lanes meet
    (a dashed lane stays where its dashes are).

    A lane is only found where its paint is clear, which stops short of the horizon (the far
    paint is a thin, faint strip). The lanes of a road are straight lines to their meeting
    point, so the far part is the same line.
    """
    vp = vp or _vanishing_point(lanes)
    if vp is None:
        return lanes
    stop = vp[1] + 0.04 * height
    extended = []
    for lane in lanes:
        (ax, ay), (bx, by) = lane["a"], lane["b"]
        far, near = ((ax, ay), (bx, by)) if ay <= by else ((bx, by), (ax, ay))
        dy = near[1] - far[1]
        if lane["solid"] and not lane.get("trail") and dy > 1e-6 and far[1] > stop:
            t = (far[1] - stop) / dy
            far = (far[0] + (far[0] - near[0]) * t, stop)
        lane = dict(lane)
        lane["a"], lane["b"] = far, near
        extended.append(lane)
    return extended


def detect_lanes(frame, cfg=None, base=None):
    """Painted lane markings of a road picture.

    ``frame`` is the colour (or grey) picture. Returns ``[(x1, y1, x2, y2, solid)]`` -
    one entry per lane, a chain of dashes counting as one lane - or an empty list when
    the picture does not look like a road (fewer than two lanes meeting at a vanishing
    point, and no single clear edge line either).
    """
    height, width = frame.shape[:2]
    dim = math.hypot(width, height)
    stripe_max = max(6.0, 0.035 * min(height, width))
    mask, value, sat, texture = _paint_mask(frame, stripe_max, base=base)
    strips = _paint_strips(mask, stripe_max, dim)
    strips.extend(s for s in _long_paint_lines(mask, dim) if s["W"] <= stripe_max)
    on_road, one_sided, weak_long = [], [], []
    for strip in strips:
        if strip["L"] >= 0.1 * dim and not _paint_colour_ok(strip, mask, sat):
            continue
        left, right = _road_sides(strip, value, sat, texture)
        strip["both"] = left >= 0.6 and right >= 0.6
        strip["side"] = max(left, right)
        # a long edge line has road on one side only
        if strip["both"] or ((left >= 0.4 or right >= 0.4) and strip["elong"] and strip["L"] >= 0.1 * dim):
            on_road.append(strip)
        elif strip["side"] >= 0.6 and strip["L"] < 0.12 * dim and _paint_colour_ok(strip, mask, sat):
            one_sided.append(strip)
        elif strip["side"] >= 0.15 and strip["elong"] and strip["L"] >= 0.12 * dim and _paint_colour_ok(strip, mask, sat):
            weak_long.append(strip)
    lanes = []
    for strip in on_road:
        if strip["elong"] and strip["L"] >= 0.12 * dim:
            ux, uy = math.cos(strip["th"]), math.sin(strip["th"])
            # a lane of a road seen from the driver's seat leans at least about 17 degrees
            # (a flatter long line is a guardrail, a fence or the horizon of a field)
            if abs(uy) >= math.sin(math.radians(17)):
                lanes.append(dict(a=(strip["cx"] - ux * strip["L"] / 2, strip["cy"] - uy * strip["L"] / 2),
                                  b=(strip["cx"] + ux * strip["L"] / 2, strip["cy"] + uy * strip["L"] / 2),
                                  n=1, solid=True, span=strip["L"], strip=strip))
    small = [s for s in on_road if s["both"] and s["L"] < 0.12 * dim]
    lanes.extend(_dash_chains(small, dim, np.random.default_rng(1)))
    # one line per lane: drop copies (same direction, lying on each other)
    lanes.sort(key=lambda l: -l["span"])
    unique = []
    for lane in lanes:
        ax, ay = lane["a"]
        bx, by = lane["b"]
        angle = math.atan2(by - ay, bx - ax)
        for k, kept in enumerate(unique):
            kx, ky = kept["a"]
            kangle = math.atan2(kept["b"][1] - ky, kept["b"][0] - kx)
            turn = abs((angle - kangle + math.pi / 2) % math.pi - math.pi / 2)
            lateral = abs(((ax + bx) / 2 - kx) * math.sin(kangle) - ((ay + by) / 2 - ky) * math.cos(kangle))
            if turn < math.radians(6) and lateral < 0.02 * dim:
                joined = _chain_with_next_dash(kept, lane, dim)
                if joined is not None:
                    unique[k] = joined
                break
        else:
            unique.append(lane)
    road = _meeting_lanes(unique, width, height, dim)
    # the lanes of a road never cross each other: a long line of paint cutting through them
    # means a drawing (crossing lines, shapes), not a road seen from the driver's seat
    others = [l for l in unique if l["span"] >= 0.25 * dim and not any(l is r for r in road)]
    if road and any(_segments_cross(o, r) for o in others for r in road):
        road = []
    if len(road) >= 2:
        road = road + _edges_toward_vanishing_point(weak_long, road, dim, height)
    road = [_centre_on_paint(l, mask, dim) if l["solid"] else l for l in road]
    if len(road) >= 2:
        road = road + _dashes_toward_vanishing_point(one_sided, road, mask, dim, height)
    meeting = _vanishing_point(road) if len(road) >= 2 else None
    if float((cfg or {}).get("lane_edges", 1.0) or 0.0) >= 0.5:
        # a wide line (a thick centre line) has two edges, each one a line of its own
        road = [e for l in road
                for e in (l["edges"] if l.get("edges") and l.get("width", 0.0) >= 0.018 * dim else [l])]
    if len(road) >= 2:
        if float((cfg or {}).get("lane_curves", 1.0) or 0.0) >= 0.5:
            top = max(0.0, (meeting[1] if meeting else 0.25 * height) - 0.04 * height)
            road = _follow_bends(road, mask, strips, dim, top, stripe_max,
                                 floor=(meeting[1] + 0.02 * height) if meeting else 0.0)
        if float((cfg or {}).get("lane_extend", 1.0) or 0.0) >= 0.5:
            road = _extend_to_horizon(road, width, height, meeting)
        road = _extend_to_border(road, width, height, dim)
        road = _dash_cut_by_border(road, strips, mask, value, sat, texture, width, height, dim)
    # a road runs down to the bottom of the picture (the camera stands on it)
    if road and max(max(l["a"][1], l["b"][1]) for l in road) < 0.7 * height:
        road = []
    if not road and len(unique) == 1 and unique[0]["solid"] and unique[0]["span"] >= 0.22 * dim \
            and max(unique[0]["a"][1], unique[0]["b"][1]) >= 0.7 * height:
        # a single clear edge line, leaning like one (not an upright or flat stripe)
        ax, ay = unique[0]["a"]
        bx, by = unique[0]["b"]
        lean = math.degrees(math.atan2(abs(by - ay), abs(bx - ax)))
        if 15.0 <= lean <= 60.0:
            road = unique
    segments = []
    for l in road:
        (ax, ay), (bx, by) = l["a"], l["b"]
        segments.append((ax, ay, bx, by, l["solid"]))
        # a lane that bends: its far end goes on from corner to corner
        last = (ax, ay) if ay <= by else (bx, by)
        for corner in l.get("trail") or ():
            segments.append((last[0], last[1], corner[0], corner[1], l["solid"]))
            last = corner
    return segments


# ---------------------------------------------------------------------------
# Pedestrian crossings (zebra stripes, dashed crossing lines)
# ---------------------------------------------------------------------------


def _beside_road(strip, value, sat, texture, reach=3.0, contrast=28, min_hits=3, min_level=0):
    """True when the road touches the strip on at least one side (dark, grey, smooth)."""
    ux, uy = math.cos(strip["th"]), math.sin(strip["th"])
    nx, ny = -uy, ux
    height, width = value.shape
    ix, iy = int(round(strip["cx"])), int(round(strip["cy"]))
    if not (0 <= ix < width and 0 <= iy < height):
        return False
    paint_level = float(value[iy, ix])
    offset = strip["W"] / 2.0 + reach
    for sign in (-1, 1):
        hits = 0
        for t in np.linspace(-0.35, 0.35, 5):
            qx = int(round(strip["cx"] + ux * t * strip["L"] + sign * nx * offset))
            qy = int(round(strip["cy"] + uy * t * strip["L"] + sign * ny * offset))
            if (0 <= qx < width and 0 <= qy < height and sat[qy, qx] <= 85
                    and value[qy, qx] <= paint_level - contrast and value[qy, qx] <= 190
                    and value[qy, qx] >= min_level and texture[qy, qx] <= 14):
                hits += 1
        if hits >= min_hits:
            return True
    return False


def _dash_on_road(strip, value, sat, texture, min_level=50):
    """True when road (dark, grey, smooth) lies beside a small dash: two distances per side,
    since a dash only a few pixels wide has little room and a lot of noise around it."""
    ux, uy = math.cos(strip["th"]), math.sin(strip["th"])
    nx, ny = -uy, ux
    height, width = value.shape
    ix, iy = int(round(strip["cx"])), int(round(strip["cy"]))
    if not (0 <= ix < width and 0 <= iy < height):
        return False
    paint_level = float(value[iy, ix])
    for sign in (-1, 1):
        hits = 0
        for reach in (2.0, 3.5):
            offset = strip["W"] / 2.0 + reach
            for t in np.linspace(-0.4, 0.4, 5):
                qx = int(round(strip["cx"] + ux * t * strip["L"] + sign * nx * offset))
                qy = int(round(strip["cy"] + uy * t * strip["L"] + sign * ny * offset))
                if (0 <= qx < width and 0 <= qy < height and sat[qy, qx] <= 85
                        and min_level <= value[qy, qx] <= min(190, paint_level - 12)
                        and texture[qy, qx] <= 16):
                    hits += 1
        if hits >= 6:
            return True
    return False


def _axis_turn(a, b):
    """Smallest angle between two directions (radians, 0 to pi/2)."""
    return abs((a - b + math.pi / 2) % math.pi - math.pi / 2)


def _zebra_rows(strips, dim):
    """Groups of similar parallel stripes standing side by side at regular distances."""
    n = len(strips)
    if n < 3:
        return []
    cx = np.array([s["cx"] for s in strips])
    cy = np.array([s["cy"] for s in strips])
    length = np.array([s["L"] for s in strips])
    width = np.array([s["W"] for s in strips])
    theta = np.array([s["th"] for s in strips])
    candidates, seen = [], set()
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = cx[j] - cx[i], cy[j] - cy[i]
            gap = math.hypot(dx, dy)
            if gap < 0.5 * min(width[i], width[j]) or gap > 0.45 * dim:
                continue
            row = math.atan2(dy, dx)
            # side by side: the stripes lie across the row, not along it (a dashed lane does)
            if _axis_turn(theta[i], row) < math.radians(10) or _axis_turn(theta[j], row) < math.radians(10):
                continue
            if _axis_turn(theta[i], theta[j]) > math.radians(20):
                continue
            ux, uy = dx / gap, dy / gap
            lateral = np.abs((cx - cx[i]) * uy - (cy - cy[i]) * ux)
            ref_l, ref_w = 0.5 * (length[i] + length[j]), 0.5 * (width[i] + width[j])
            inside = ((lateral <= 0.2 * ref_l)
                      & (length >= ref_l / 2.0) & (length <= ref_l * 2.0)
                      & (width >= ref_w / 3.0) & (width <= ref_w * 3.0)
                      & (np.array([_axis_turn(t, theta[i]) for t in theta]) <= math.radians(16)))
            if inside.sum() < 3:
                continue
            key = tuple(np.nonzero(inside)[0])
            if key not in seen:
                seen.add(key)
                candidates.append(key)
    candidates.sort(key=lambda k: -len(k))
    used = np.zeros(n, dtype=bool)
    rows = []
    for key in candidates:
        members = [m for m in key if not used[m]]
        if len(members) < 3:
            continue
        # evenly spaced (perspective makes the steps change slowly, not jump): drop the
        # member that spoils the spacing most until the rest is regular
        def uneven(group):
            centres = np.array([(cx[m], cy[m]) for m in group])
            vx, vy, x0, y0 = _fit_through(centres)
            steps = np.diff(np.sort((centres[:, 0] - x0) * vx + (centres[:, 1] - y0) * vy))
            if len(steps) == 0 or steps.min() <= 4.0:
                return 99.0
            return float(steps.max() / steps.min())
        while len(members) >= 3 and uneven(members) > 2.4:
            trials = [(uneven(members[:k] + members[k + 1:]), k) for k in range(len(members))]
            members = members[:min(trials)[1]] + members[min(trials)[1] + 1:]
        if len(members) < 4:
            continue
        # stripe and gap are about equally wide: the step between stripes is 1.2 to 5 stripe widths
        centres = np.array([(cx[m], cy[m]) for m in members])
        vx, vy, x0, y0 = _fit_through(centres)
        step = float(np.mean(np.diff(np.sort((centres[:, 0] - x0) * vx + (centres[:, 1] - y0) * vy))))
        thickness = float(np.mean([min(length[m], width[m] * 4.0) for m in members])) / 4.0
        if not (1.2 * thickness <= step <= 5.0 * max(thickness, 1.0) + 0.1 * dim):
            continue
        used[members] = True
        rows.append(members)
    return rows


def _grow_row(members, strips):
    """Add the stripes that continue a zebra row at its ends (the first and last ones are
    often wider, shorter or fainter than the rest)."""
    members = list(members)
    for _ in range(3):
        centres = np.array([(strips[m]["cx"], strips[m]["cy"]) for m in members])
        vx, vy, x0, y0 = _fit_through(centres)
        along = (centres[:, 0] - x0) * vx + (centres[:, 1] - y0) * vy
        order = np.argsort(along)
        steps = np.diff(along[order])
        typical = float(np.median(steps))
        ref_theta = float(np.median([strips[m]["th"] for m in members]))
        ref_l = float(np.median([strips[m]["L"] for m in members]))
        best = None
        for k, c in enumerate(strips):
            if k in members:
                continue
            t = (c["cx"] - x0) * vx + (c["cy"] - y0) * vy
            lateral = abs((c["cx"] - x0) * vy - (c["cy"] - y0) * vx)
            reach = min(abs(t - along.min()), abs(t - along.max()))
            beyond = t < along.min() - 0.5 * typical or t > along.max() + 0.5 * typical
            if (beyond and reach <= 1.7 * typical and lateral <= 0.25 * ref_l
                    and _axis_turn(c["th"], ref_theta) <= math.radians(25) and c["L"] >= 0.4 * ref_l
                    and c["L"] <= 2.0 * ref_l and (best is None or reach < best[0])):
                best = (reach, k)
        if best is None:
            break
        members.append(best[1])
    return members


def _crosswalk_box(points):
    """Outline of the crossing: the smallest rectangle round the stripe (or dash) ends."""
    corners = cv2.boxPoints(cv2.minAreaRect(np.asarray(points, np.float32)))
    return [(float(x), float(y)) for x, y in corners]


def _regular_run(members, along):
    """The longest stretch of a dash chain whose dashes sit at whole multiples of one pitch
    (a dash may be missing or worn away; a stray dash further on breaks the run)."""
    if len(members) < 3:
        return []
    steps = np.diff(along)
    shortest = float(steps.min())
    if shortest < 3.0:
        return []
    base = float(np.median(steps[steps <= 1.5 * shortest]))
    best, run = [], [0]
    for k, step in enumerate(steps):
        multiple = step / base
        if abs(multiple - round(multiple)) <= 0.3 and 1 <= round(multiple) <= 2:
            run.append(k + 1)
        else:
            best = max(best, run, key=len)
            run = [k + 1]
    best = max(best, run, key=len)
    return [members[k] for k in best]


def _detect_crosswalks_at_size(frame, cfg=None, base=None, stats=None, dashed=True):
    """Pedestrian crossings as ``[(polygon, stripe_count)]``, one entry per crossing.

    Two kinds: zebra stripes (similar bright bars side by side at regular distances, on
    the road) and dashed crossing lines (two parallel dashed rows close to each other).
    """
    height, width = frame.shape[:2]
    dim = math.hypot(width, height)
    stripe_max = max(6.0, 0.05 * min(height, width))
    wide_max = 1.5 * stripe_max  # the stripes nearest to the camera are wide
    base = base if base is not None else paint_base(frame)
    faint_mask, value, sat, texture = _paint_mask(frame, stripe_max, faint=True, base=base)

    def bars(paint, limit):
        return [s for s in _paint_strips(paint, limit, dim)
                if s["L"] >= 0.012 * dim and s["L"] / s["W"] >= 1.6
                and _beside_road(s, value, sat, texture, contrast=12, min_hits=2, min_level=50)]
    strips = bars(faint_mask, stripe_max)
    if len(strips) >= 3:  # a crossing needs stripes; only then look for the wide ones nearest the camera
        wide_mask = _paint_mask(frame, wide_max, faint=True, base=base)[0]
        for wide in bars(wide_mask, wide_max):
            if all(math.hypot(wide["cx"] - s["cx"], wide["cy"] - s["cy"]) > 0.25 * wide["L"] for s in strips):
                strips.append(wide)
    found = []
    if stats is not None:
        stats["bars"] = len(strips)
    for members in _zebra_rows([s for s in strips], dim):
        members = _grow_row(members, strips)
        points = []
        for m in members:
            s = strips[m]
            ux, uy = math.cos(s["th"]), math.sin(s["th"])
            points += [(s["cx"] - ux * s["L"] / 2, s["cy"] - uy * s["L"] / 2),
                       (s["cx"] + ux * s["L"] / 2, s["cy"] + uy * s["L"] / 2)]
        box = _crosswalk_box(points)
        rect = cv2.boxPoints(cv2.minAreaRect(np.asarray(points, np.float32)))
        sides = sorted((math.hypot(rect[1][0] - rect[0][0], rect[1][1] - rect[0][1]),
                        math.hypot(rect[2][0] - rect[1][0], rect[2][1] - rect[1][1])))
        # texture (bricks, tiles) is full of bars like these all over; a crossing stands out
        row_l = float(np.median([strips[m]["L"] for m in members]))
        row_w = float(np.median([strips[m]["W"] for m in members]))
        elsewhere = sum(1 for k, c in enumerate(strips) if k not in members
                        and 0.5 * row_l <= c["L"] <= 2.0 * row_l and 0.4 * row_w <= c["W"] <= 2.5 * row_w)
        if elsewhere > 2.3 * len(members):
            continue
        if sides[0] >= 0.1 * sides[1]:  # a crossing is a block, not a thin line of stripes
            found.append((box, len(members), points))
    # dashed crossing: two near-parallel dashed rows, one next to the other
    small = []
    mask = _paint_mask(frame, stripe_max, base=base)[0] if dashed else None
    for s in (_paint_strips(mask, stripe_max, dim) if dashed else []):
        if s["L"] >= 0.12 * dim:
            continue
        if s["L"] >= 1.6 * s["W"] and _dash_on_road(s, value, sat, texture):
            s["strict"] = _beside_road(s, value, sat, texture, reach=2.0, min_level=50)
            small.append(s)
    if stats is not None:
        stats["dashes"] = len(small)
    rows = _dash_chains(small, dim, np.random.default_rng(2), min_slope_deg=0.0)
    for r in rows:
        r["members"] = _regular_run(r["members"], r["along"])
    rows = [r for r in rows if len(r["members"]) >= 3]
    taken = [False] * len(rows)
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if taken[i] or taken[j]:
                continue
            a, b = rows[i], rows[j]
            ang_a = math.atan2(a["b"][1] - a["a"][1], a["b"][0] - a["a"][0])
            ang_b = math.atan2(b["b"][1] - b["a"][1], b["b"][0] - b["a"][0])
            if _axis_turn(ang_a, ang_b) > math.radians(8):
                continue
            ux, uy = math.cos(ang_a), math.sin(ang_a)

            def along(c):
                return (c["cx"] - a["a"][0]) * ux + (c["cy"] - a["a"][1]) * uy

            def across(c):
                return (c["cx"] - a["a"][0]) * uy - (c["cy"] - a["a"][1]) * ux
            lateral = abs(float(np.median([across(c) for c in b["members"]]))
                          - float(np.median([across(c) for c in a["members"]])))
            # the rows have to run side by side over most of their length
            spans_a = [along(c) for c in a["members"]]
            spans_b = [along(c) for c in b["members"]]
            shared = min(max(spans_a), max(spans_b)) - max(min(spans_a), min(spans_b))
            shortest = min(max(spans_a) - min(spans_a), max(spans_b) - min(spans_b))
            inner_a, inner_b = a["members"], b["members"]
            if shared < 0.6 * shortest or len(inner_a) < 3 or len(inner_b) < 3 or max(max(spans_a), max(spans_b)) - min(min(spans_a), min(spans_b)) > 0.3 * dim:
                continue
            dash = float(np.median([c["L"] for c in inner_a + inner_b]))
            lengths = np.array([c["L"] for c in inner_a + inner_b])
            if float(np.median(np.abs(lengths - dash))) > 0.35 * dash:
                continue  # the dashes of a crossing are alike

            def pitch(inner):
                steps = np.diff(np.sort([along(c) for c in inner]))
                return float(steps.min()), True
            (pitch_a, ok_a), (pitch_b, ok_b) = pitch(inner_a), pitch(inner_b)
            if max(pitch_a, pitch_b) > 1.35 * min(pitch_a, pitch_b):
                continue  # the same pitch in both rows
            both = inner_a + inner_b
            solid = sum(1 for c in both if c.get("strict")) / float(len(both))
            # dashes shorter than their pitch, the rows about one to two pitches apart
            if solid < 0.3 or dash > 0.8 * pitch_a or not 0.5 * pitch_a <= lateral <= 2.6 * pitch_a:
                continue
            if True:
                taken[i] = taken[j] = True
                # both rows of a crossing run over the same stretch: a dash a row lacks at an end
                # (the faintest one) is looked for where the pitch puts it
                inner_a, inner_b = list(inner_a), list(inner_b)
                for inner, other_spans in ((inner_a, spans_b), (inner_b, spans_a)):
                    own = [along(c) for c in inner]
                    mid = float(np.median([across(c) for c in inner]))
                    pitch_own = pitch_a if inner is inner_a else pitch_b
                    for sign, edge in ((1.0, max(other_spans)), (-1.0, min(other_spans))):
                        for _ in range(2):
                            end = max(own) if sign > 0 else min(own)
                            if sign * (edge - end) < 0.6 * pitch_own:
                                break
                            want = end + sign * pitch_own
                            px_ = a["a"][0] + want * ux + mid * uy
                            py_ = a["a"][1] + want * uy - mid * ux
                            r = max(2, int(round(0.3 * pitch_own)))
                            x0, y0 = int(round(px_)), int(round(py_))
                            if not (r <= x0 < width - r and r <= y0 < height - r):
                                break
                            ys_, xs_ = np.nonzero(mask[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1])
                            if len(xs_) < 3:
                                break
                            inner.append(dict(cx=float(xs_.mean()) + x0 - r, cy=float(ys_.mean()) + y0 - r,
                                              L=dash, W=float(np.median([c["W"] for c in both])),
                                              th=float(np.median([c["th"] for c in both]))))
                            own.append(want)
                pts = []
                for c in inner_a + inner_b:
                    cux, cuy = math.cos(c["th"]), math.sin(c["th"])
                    pts += [(c["cx"] - cux * c["L"] / 2, c["cy"] - cuy * c["L"] / 2),
                            (c["cx"] + cux * c["L"] / 2, c["cy"] + cuy * c["L"] / 2)]
                found.append((_crosswalk_box(pts), len(inner_a) + len(inner_b), pts))
    # one entry per crossing: the better supported one wins where boxes overlap
    found.sort(key=lambda f: -f[1])
    kept = []  # (box, count, points)
    for box, count, points in found:
        area = cv2.contourArea(np.array(box, np.float32))
        overlap = False
        for other, _, _ in kept:
            inter = cv2.intersectConvexConvex(np.array(box, np.float32), np.array(other, np.float32))[0]
            if inter > 0.3 * min(area, cv2.contourArea(np.array(other, np.float32))):
                overlap = True
                break
        if not overlap:
            kept.append((box, count, points))
    return [(box, count) for box, count, _ in kept]


_CROSSWALK_SIDES = (480.0, 360.0, 640.0)


def detect_crosswalks(frame, cfg=None, base=None, dashed=True):
    """Pedestrian crossings as ``[(polygon, stripe_count)]``, one entry per crossing.

    ``dashed=False`` skips the search for crossings drawn as two dashed rows (a picture of a
    road seen from the driver's seat has none). The limits of the search are in pixels, and a worn crossing sits right at some of them.
    A picture with a shorter side over 480 px is therefore searched at a few fixed sizes
    (shorter side 480, then 360 and 640 px) and the results are merged: a crossing missed at
    one size is usually found at another, whatever the resolution of the picture. The other
    sizes are only tried when the first one saw bars or dashes that could make a crossing, and
    their finds must be surer (5 stripes). A small picture (video frame) is searched as it is.
    The polygons are in the coordinates of ``frame``.
    """
    height, width = frame.shape[:2]
    if min(height, width) <= _CROSSWALK_SIDES[0] + 8:
        return _detect_crosswalks_at_size(frame, cfg, base, None, dashed)
    found = []
    stats = {}
    for side in _CROSSWALK_SIDES:
        scale = side / float(min(height, width))
        size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        results = [([(x / scale, y / scale) for x, y in polygon], count)
                   for polygon, count in _detect_crosswalks_at_size(resized, cfg, None, stats, dashed)]
        if side != _CROSSWALK_SIDES[0]:
            results = [r for r in results if r[1] >= 5]  # a second size has to be surer
        found.extend(results)
        if side == _CROSSWALK_SIDES[0] and (found or (stats.get("bars", 0) < 4 and stats.get("dashes", 0) < 6)):
            break  # found already, or nothing there that could be a crossing
    found.sort(key=lambda f: -f[1])
    kept = []
    for polygon, count in found:
        outline = np.array(polygon, np.float32)
        area = cv2.contourArea(outline)
        if not any(cv2.intersectConvexConvex(outline, np.array(other, np.float32))[0]
                   > 0.3 * min(area, cv2.contourArea(np.array(other, np.float32))) for other, _ in kept):
            kept.append((polygon, count))
    return kept


# ---------------------------------------------------------------------------
# Small, dense round objects (cells, beads, pills)
# ---------------------------------------------------------------------------

_SMALL_MAX_OBJECTS = 5000
# Share of the candidate regions that must be whole objects, and the largest relative
# spread (median absolute deviation / median) of their radii: a blood smear has ~70 %
# whole cells at ~10 % spread, texture 5 to 28 % at 14 to 24 %.
_SMALL_MIN_WHOLE_SHARE = 0.4
_SMALL_MAX_SPREAD = 0.2


def detect_small_round(gray, max_radius_px=14.0, min_radius_px=3.0, as_ellipses=False):
    """Small round objects that touch or overlap, found by their dark rims.

    The percentage-based circle search cannot see objects a few pixels wide and
    ignores most of a crowd of touching ones. Here every region enclosed by a dark
    rim is a candidate: a single round region is one object, a merged cluster is
    split at the maxima of its distance transform. A region has to be darker than the
    background (an enclosed gap between objects is not an object) and the objects
    must form a crowd of similar size, otherwise nothing is returned, so ordinary
    pictures (text counters, texture) do not produce circles.

    Returns circles (N, 3) or, with ``as_ellipses``, ``[((cx, cy), (w, h), angle)]``.
    """
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    rmin = max(2.5, float(min_radius_px))
    rmax = max(rmin + 1.0, float(max_radius_px))
    g = cv2.GaussianBlur(gray, (0, 0), 1.0)
    p5, p95, p97 = (float(v) for v in np.percentile(g, [5, 95, 97]))
    span = p97 - p5
    if span < 24.0:
        return [] if as_ellipses else np.empty((0, 3))
    # local background: the brightest level around, so uneven lighting does not matter
    side = max(15, int(3 * rmax) | 1)
    background = cv2.GaussianBlur(
        cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))), (0, 0), 0.9 * side / 3.0)
    block = max(15, int(2.4 * rmax) | 1)
    rim = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                block, float(np.clip(0.02 * (p95 - p5), 1.5, 8.0))) > 0
    seal = 3 if rmax < 8 else 5
    rim = cv2.morphologyEx(rim.astype(np.uint8), cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seal, seal)))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(
        (1 - rim).astype(np.uint8), connectivity=4)
    area_min, area_max = math.pi * rmin ** 2 * 0.8, math.pi * rmax ** 2 * 1.2
    around = cv2.GaussianBlur(gray, (0, 0), 8.0)
    found = []  # (cx, cy, r, ellipse or None, rank, darkness)
    for i in range(1, count):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < area_min or area > 12.0 * area_max:
            continue
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        sub = (labels[y:y + bh, x:x + bw] == i).astype(np.uint8)
        patch = g[y:y + bh, x:x + bw]
        contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        roundness = 4.0 * math.pi * area / (perimeter * perimeter + _EPS)
        solid = area / (cv2.contourArea(cv2.convexHull(contour)) + _EPS)
        if area <= area_max and roundness >= 0.72 and solid >= 0.9:
            dark = float((background[y:y + bh, x:x + bw][sub > 0].astype(np.float32) - patch[sub > 0]).mean())
            ellipse = None
            if as_ellipses and len(contour) >= 5:
                (ex, ey), axes, angle = cv2.fitEllipse(contour)  # in the patch: shift back
                ellipse = ((ex + x, ey + y), axes, angle)
            found.append((float(centres[i][0]), float(centres[i][1]), math.sqrt(area / math.pi),
                          ellipse, 1, dark))
            continue
        # a merged cluster: one object per maximum of the distance transform
        dist = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        k = max(3, int(round(rmin * 1.2)) | 1)
        peaks = (dist == cv2.dilate(dist, np.ones((k, k), np.uint8))) & (dist >= 0.8 * rmin)
        py, px = np.nonzero(peaks)
        kept = []
        for j in np.argsort(-dist[py, px]):
            radius = float(dist[py[j], px[j]])
            if radius > rmax:
                continue
            if any((px[j] - kx) ** 2 + (py[j] - ky) ** 2 < (0.9 * max(radius, kr)) ** 2
                   for kx, ky, kr in kept):
                continue
            kept.append((int(px[j]), int(py[j]), radius))
        for kx, ky, radius in kept:
            dark = float(background[y + ky, x + kx]) - float(patch[ky, kx])
            found.append((x + kx + 0.0, y + ky + 0.0, radius, None, 0, dark))
    if len(found) < 12:
        return [] if as_ellipses else np.empty((0, 3))
    # the objects are darker than the gaps between them: the typical single region sets
    # the bar (a gap is ~0, an object at least half of the typical one)
    typical = float(np.median([f[5] for f in found if f[4] == 1] or [f[5] for f in found]))
    dark_min = max(4.0, 0.55 * typical)
    found = [f for f in found if f[5] >= dark_min]
    if len(found) < 12:
        return [] if as_ellipses else np.empty((0, 3))
    # A crowd: most regions are whole objects (rim closed all around) and they are alike.
    # Texture gives few whole regions and widely varying ones, so it returns nothing.
    singles = np.array([f[2] for f in found if f[4] == 1])
    if len(singles) < 12 or len(singles) < _SMALL_MIN_WHOLE_SHARE * len(found):
        return [] if as_ellipses else np.empty((0, 3))
    median = float(np.median(singles))
    if median <= 0 or float(np.median(np.abs(singles - median))) / median > _SMALL_MAX_SPREAD:
        return [] if as_ellipses else np.empty((0, 3))
    kept = []
    for f in sorted(found, key=lambda f: (-f[4], -f[2])):
        cx, cy, r = f[0], f[1], f[2]
        if not (0.6 * median <= r <= 1.8 * median):
            continue
        if around[min(int(cy), around.shape[0] - 1), min(int(cx), around.shape[1] - 1)] < 0.55 * p97:
            continue
        if any((cx - o[0]) ** 2 + (cy - o[1]) ** 2 < (0.85 * max(r, o[2])) ** 2 for o in kept):
            continue
        kept.append(f)
    kept = kept[:_SMALL_MAX_OBJECTS]
    if len(kept) < 12:
        return [] if as_ellipses else np.empty((0, 3))
    rim_half = 1.0  # the region is inside the rim: add half of it back
    if as_ellipses:
        result = []
        for cx, cy, r, ellipse, _, _ in kept:
            if ellipse is not None:
                (ex, ey), (ew, eh), ang = ellipse
                result.append(((ex, ey), (ew + 2 * rim_half, eh + 2 * rim_half), ang))
            else:
                result.append(((cx, cy), (2 * (r + rim_half), 2 * (r + rim_half)), 0.0))
        return result
    return np.array([(cx, cy, r + rim_half) for cx, cy, r, _, _, _ in kept], dtype=np.float64)


def detect_small_round_tiled(gray, max_radius_px, min_radius_px, as_ellipses=False,
                             tile=1600, overlap=64):
    """``detect_small_round`` for pictures of any size: big ones are cut into tiles.

    Every tile is judged on its own (the lighting and the object size are the same
    inside a tile), so memory stays flat and a crowd in one corner is found even if
    the rest of the picture is empty. Objects found twice in the overlap are merged.
    """
    height, width = gray.shape[:2]
    if max(height, width) <= int(tile * 1.25):
        return detect_small_round(gray, max_radius_px, min_radius_px, as_ellipses)
    step = tile - overlap
    found = []  # (cx, cy, radius, payload)
    for y0 in range(0, max(1, height - overlap), step):
        for x0 in range(0, max(1, width - overlap), step):
            y1, x1 = min(height, y0 + tile), min(width, x0 + tile)
            part = detect_small_round(gray[y0:y1, x0:x1], max_radius_px, min_radius_px, as_ellipses)
            if as_ellipses:
                for (cx, cy), (w, h), angle in part:
                    found.append((cx + x0, cy + y0, 0.25 * (w + h), ((cx + x0, cy + y0), (w, h), angle)))
            else:
                for cx, cy, r in part:
                    found.append((cx + x0, cy + y0, r, (cx + x0, cy + y0, r)))
    kept = []
    for item in found:
        if any((item[0] - o[0]) ** 2 + (item[1] - o[1]) ** 2 < (0.8 * max(item[2], o[2])) ** 2
               for o in kept):
            continue
        kept.append(item)
    kept = kept[:_SMALL_MAX_OBJECTS]
    if as_ellipses:
        return [item[3] for item in kept]
    return np.array([item[3] for item in kept], dtype=np.float64).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Ellipses
# ---------------------------------------------------------------------------

def _ellipse_samples(ellipse, samples=240):
    (cx, cy), (w, h), angle = ellipse
    a, b = w / 2.0, h / 2.0
    phi = math.radians(angle)
    cp, sp = math.cos(phi), math.sin(phi)
    t = np.linspace(0.0, 2 * math.pi, samples, endpoint=False)
    lx, ly = a * np.cos(t), b * np.sin(t)
    x = cx + lx * cp - ly * sp
    y = cy + lx * sp + ly * cp
    # outward normal of the ellipse in local frame, rotated into image frame
    nlx, nly = np.cos(t) / max(a, _EPS), np.sin(t) / max(b, _EPS)
    norm = np.hypot(nlx, nly) + _EPS
    nlx, nly = nlx / norm, nly / norm
    return x, y, nlx * cp - nly * sp, nlx * sp + nly * cp, t


def _ellipse_residual(ellipse, px, py):
    (cx, cy), (w, h), angle = ellipse
    a, b = max(w / 2.0, _EPS), max(h / 2.0, _EPS)
    phi = math.radians(angle)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = px - cx, py - cy
    u = dx * cp + dy * sp
    v = -dx * sp + dy * cp
    k = np.sqrt((u / a) ** 2 + (v / b) ** 2) + _EPS
    # first-order geometric distance
    return np.abs(k - 1.0) * np.sqrt(u * u + v * v) / k


def _fit_ellipse_robust(x, y, tol):
    pts = np.column_stack((x, y)).astype(np.float32)
    ellipse = None
    for _ in range(4):
        if len(pts) < 12:
            return None
        try:
            ellipse = cv2.fitEllipseDirect(pts)
        except cv2.error:
            return None
        res = _ellipse_residual(ellipse, pts[:, 0], pts[:, 1])
        keep = res <= tol
        if keep.all() or keep.sum() < 12:
            break
        pts = pts[keep]
    return ellipse


def _edge_chains(ed, min_len=14, junction_neighbours=5):
    """Split the edge map at branch points into simple curve pieces (chains).

    A closed outline that touches clutter (relief, texture) is one huge
    connected component, which cannot be fitted as a whole. Cutting at
    branches gives short clean pieces that can seed a fit.
    """
    edges = (ed.edges > 0).astype(np.uint8)
    neighbours = cv2.filter2D(edges, -1, np.ones((3, 3), np.float32),
                              borderType=cv2.BORDER_CONSTANT) - edges
    branch = ((edges > 0) & (neighbours >= junction_neighbours)).astype(np.uint8)
    pieces = edges.copy()
    pieces[cv2.dilate(branch, np.ones((3, 3), np.uint8)) > 0] = 0
    count, labels = cv2.connectedComponents(pieces, connectivity=8)
    ys, xs = np.nonzero(pieces)
    owner = labels[ys, xs]
    order = np.argsort(owner)
    xs, ys, owner = xs[order], ys[order], owner[order]
    starts = np.searchsorted(owner, np.arange(1, count))
    stops = np.append(starts[1:], len(owner))
    chains = [(xs[a:b].astype(np.float32), ys[a:b].astype(np.float32))
              for a, b in zip(starts, stops) if b - a >= min_len]
    chains.sort(key=lambda chain: -len(chain[0]))
    return chains


def _grow_ellipse(ed, ellipse, tol):
    """Refit ``ellipse`` to every edge pixel lying on its outline (a few rounds)."""
    for _ in range(3):
        (cx, cy), (w, h), _angle = ellipse
        reach = max(w, h) / 2.0 + 3.0 * tol
        near = (np.abs(ed.xs - cx) <= reach) & (np.abs(ed.ys - cy) <= reach)
        px, py = ed.xs[near], ed.ys[near]
        if len(px) < 12:
            return None
        on_outline = _ellipse_residual(ellipse, px, py) <= 1.5 * tol
        if on_outline.sum() < 12:
            return None
        ellipse = _fit_ellipse_robust(px[on_outline], py[on_outline], tol)
        if ellipse is None:
            return None
    return ellipse


def _verify_ellipse(ed, ellipse, min_support, min_cover, min_axis):
    """Score of ``ellipse`` (support x coverage) or None when it is not backed by edges."""
    d = ed.dimension
    (_cx, _cy), (w, h), _angle = ellipse
    major, minor = max(w, h), min(w, h)
    if minor < 2 * min_axis or major > 0.9 * d or minor / major < 0.15:
        return None
    sx, sy, nx, ny, t = _ellipse_samples(ellipse)
    inside, supported = _supported_samples(ed, sx, sy, nx, ny, tol=1.8, min_cos=0.78)
    visible = int(inside.sum())
    if visible < 60:
        return None
    support = float(supported.sum()) / visible
    cover = _angular_coverage(t[supported], 72)
    if support < min_support or cover < min_cover:
        return None
    return support * cover


def _ellipse_overlap(first, second):
    """Intersection over union of the two filled ellipses."""
    corners = np.vstack((cv2.boxPoints(first), cv2.boxPoints(second)))
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    scale = min(1.0, 120.0 / max(x1 - x0, y1 - y0, 1.0))
    width, height = int((x1 - x0) * scale) + 3, int((y1 - y0) * scale) + 3

    def draw(ellipse):
        (cx, cy), (w, h), angle = ellipse
        mask = np.zeros((height, width), np.uint8)
        cv2.ellipse(mask, (int((cx - x0) * scale) + 1, int((cy - y0) * scale) + 1),
                    (max(1, int(w * scale / 2)), max(1, int(h * scale / 2))), angle, 0, 360, 1, -1)
        return mask

    a, b = draw(first), draw(second)
    return float((a & b).sum()) / float((a | b).sum() + _EPS)


# Share of the outline (in angle) that must lie on edges for a full ellipse.
_ELLIPSE_MIN_COVER = 0.6


def detect_ellipses(ed, partial=False, cfg=None):
    """Ellipses fitted to edge pixels and verified around the whole outline.

    Two sources of candidates are combined: whole connected edge groups (clean
    scenes) and short chains cut at branch points (outlines that touch clutter,
    such as coins on a textured table seen from the side).
    """
    d = ed.dimension
    if ed.count < 20:
        return []
    min_axis = max(3.0, _get(cfg, "min_axis_pct", 5.0) / 100.0 * d)
    min_support = _get(cfg, "min_support_pct", 40.0 if partial else 60.0) / 100.0
    min_cover = 0.2 if partial else _ELLIPSE_MIN_COVER
    max_ellipses = int(_get(cfg, "max_ellipses", 40))
    tol = max(1.6, 0.006 * d)
    candidates = []

    closed = cv2.morphologyEx(ed.edges, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    count, labels = cv2.connectedComponents(closed, connectivity=8)
    ey, ex = np.nonzero(ed.edges)
    lab = labels[ey, ex]
    for k in range(1, count):
        sel = lab == k
        if int(sel.sum()) >= 25:
            ellipse = _fit_ellipse_robust(ex[sel].astype(np.float32), ey[sel].astype(np.float32), tol)
            if ellipse is not None:
                candidates.append(ellipse)

    for junction_neighbours in (5, 8):
        for x, y in _edge_chains(ed, 14, junction_neighbours)[:1500]:
            ellipse = _fit_ellipse_robust(x, y, tol)
            if ellipse is not None:
                ellipse = _grow_ellipse(ed, ellipse, tol)
            if ellipse is not None:
                candidates.append(ellipse)

    scored = []
    for ellipse in candidates:
        score = _verify_ellipse(ed, ellipse, min_support, min_cover, min_axis)
        if score is not None:
            scored.append((score, ellipse))
    scored.sort(key=lambda item: -item[0])
    kept = []
    for _, ellipse in scored:
        if any(_ellipse_overlap(ellipse, other) > 0.5 for other in kept):
            continue
        kept.append(ellipse)
    return kept[:max_ellipses]


def drop_lines_on_ellipses(lines, ellipses):
    """Remove straight pieces that only trace the outline of a detected ellipse."""
    lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4)
    if not len(lines) or not len(ellipses):
        return lines
    keep = np.ones(len(lines), dtype=bool)
    for ellipse in ellipses:
        (_cx, _cy), (w, h), _angle = ellipse
        tolerance = max(3.5, 0.04 * max(w, h))
        on_a = _ellipse_residual(ellipse, lines[:, 0], lines[:, 1]) <= tolerance
        on_b = _ellipse_residual(ellipse, lines[:, 2], lines[:, 3]) <= tolerance
        keep &= ~(on_a & on_b)
    return lines[keep]


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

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
        if any(_iou(box, k[2]) > (0.6 if label == k[0] else 0.8) for k in kept):
            continue
        # a smaller outline of any kind inside a kept one that it nearly fills (the inner
        # edge of a sign's border, the face of a component) is the same object
        if any(_nested_in(box, k[2]) for k in kept):
            continue
        # letters and symbols printed on a sign are marks on it, not shapes of their own
        # (a component on a board is: only round and many-sided parents count)
        if any(k[0] not in ("rectangle", "square", "quadrilateral")
               and _nested_in(box, k[2], inside=0.95, fill=0.0)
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
            overlap = _iou(box, (cx - r, cy - r, cx + r, cy + r))
            if overlap > best:
                best = overlap
                outline = cv2.ellipse2Poly((int(round(cx)), int(round(cy))),
                                           (max(1, int(round(r))), max(1, int(round(r)))),
                                           0, 0, 360, 5)
        for ellipse in ellipses:
            (cx, cy), (w, h), angle = ellipse
            corners = cv2.boxPoints(ellipse)
            overlap = _iou(box, (corners[:, 0].min(), corners[:, 1].min(),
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


def _ring_contrast(lab, cx, cy, r, sectors=24):
    """Colour step across the rim of a circle, one value per sector.

    A round object differs from its surroundings all the way round: the mean
    colour just inside the rim is compared with the mean just outside it.
    """
    height, width = lab.shape[:2]
    angles = np.linspace(0.0, 2 * math.pi, sectors * 4, endpoint=False).reshape(sectors, 4)

    def ring(radius):
        xs = np.clip(np.rint(cx + radius * np.cos(angles)).astype(int), 0, width - 1)
        ys = np.clip(np.rint(cy + radius * np.sin(angles)).astype(int), 0, height - 1)
        return lab[ys, xs].mean(axis=1)

    inside = (ring(0.82 * r) + ring(0.70 * r)) / 2.0
    outside = (ring(1.18 * r) + ring(1.32 * r)) / 2.0
    return np.linalg.norm(inside - outside, axis=1)


def detect_round_objects(image, min_radius_pct=0.9, max_objects=60):
    """Round objects that are seen by their colour step, not by a closed edge.

    Capacitor cans, nuts and mounting holes on a circuit board have a rim that the
    edge map breaks into pieces (glare, print, a lead running past), so neither the
    contour search nor the 66 % edge support of the circle search accepts them. Here
    OpenCV's gradient voting proposes circles and each one is kept only when the colour
    just inside its rim differs from the colour just outside it on (almost) every
    sector. A smaller circle inside a kept one (a hole in a nut, a ring on a can) is
    the same object.

    Returns a list of ``("circle", polygon (N,2), bbox (x1,y1,x2,y2))``.
    """
    image = np.asarray(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    lab8 = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    # a hole in a green board is a colour change, with little brightness change at its rim
    green = cv2.GaussianBlur(lab8[:, :, 1], (5, 5), 1.2)
    lab = cv2.GaussianBlur(lab8.astype(np.float32), (3, 3), 0.8)
    d = math.sqrt(float(width * height))
    min_r = max(5, int(min_radius_pct / 100.0 * d))
    max_r = int(0.2 * min(height, width))
    if max_r <= min_r:
        return []
    proposals = []
    # OpenCV keeps only the strongest peaks of one run, so the smallest parts are
    # only proposed when the radius range starts above the many mid-sized ones.
    for plane in (gray, green):
        for low in sorted({min_r, int(1.3 * min_r), int(1.7 * min_r)}):
            if low >= max_r:
                continue
            for param2 in (0.8, 0.7):
                try:
                    out = cv2.HoughCircles(plane, cv2.HOUGH_GRADIENT_ALT, dp=1.5,
                                           minDist=max(6.0, 0.015 * d), param1=200, param2=param2,
                                           minRadius=low, maxRadius=max_r)
                except cv2.error:
                    out = None
                if out is not None:
                    proposals.extend(tuple(map(float, c)) for c in out.reshape(-1, 3))
    good = []
    for cx, cy, r in proposals:
        step = _ring_contrast(lab, cx, cy, r)
        if float((step >= 14.0).mean()) >= 0.75 and float(np.median(step)) >= 22.0:
            good.append((cx, cy, r, float(np.median(step))))
    good.sort(key=lambda c: -c[2])
    kept = []
    for cx, cy, r, score in good:
        same = False
        for kx, ky, kr, _ in kept:
            dist = math.hypot(cx - kx, cy - ky)
            if dist < 0.6 * kr or (dist < 0.35 * min(r, kr) and abs(r - kr) < 0.2 * kr):
                same = True
                break
        if not same:
            kept.append((cx, cy, r, score))
    shapes = []
    for cx, cy, r, _ in kept[:max_objects]:
        polygon = cv2.ellipse2Poly((int(round(cx)), int(round(cy))),
                                   (max(1, int(round(r))), max(1, int(round(r)))), 0, 0, 360, 5)
        box = (int(round(cx - r)), int(round(cy - r)), int(round(cx + r)), int(round(cy + r)))
        shapes.append(("circle", polygon.reshape(-1, 2).astype(np.float64), box))
    return shapes


def _rect_segments(gray):
    """Straight line segments of the picture (LSD), or an empty array when it is not available."""
    try:
        found = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    except (AttributeError, cv2.error):
        return np.zeros((0, 4))
    return np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(np.float64)


def _rect_axis(segs, min_len):
    """Direction (degrees, -45..45) most long segments run along; the box sides follow it."""
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = length >= min_len
    if not keep.any():
        return 0.0
    angle = np.degrees(np.arctan2(segs[keep, 3] - segs[keep, 1], segs[keep, 2] - segs[keep, 0])) % 90.0
    hist = np.bincount(np.minimum(angle.astype(int), 89), weights=length[keep], minlength=90)
    hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(5) / 5, mode="same")[3:-3]
    theta = float(np.argmax(hist)) + 0.5
    return theta - 90.0 if theta > 45.0 else theta


def _rect_clusters(items, tol, gap, min_span):
    """Merge collinear segments (position, start, end, length) into long edges."""
    clusters = []
    for pos, a, b, ln in sorted(items):
        for c in clusters:
            if abs(c["pos"] - pos) <= tol and a <= c["b"] + gap and b >= c["a"] - gap:
                c["a"], c["b"] = min(c["a"], a), max(c["b"], b)
                c["len"] += ln
                c["pos"] = (c["pos"] * c["n"] + pos) / (c["n"] + 1)
                c["n"] += 1
                break
        else:
            clusters.append(dict(pos=pos, a=a, b=b, len=ln, n=1))
    return [c for c in clusters if c["b"] - c["a"] >= min_span]


def _rect_support(clusters, pos, a, b, tol):
    """Share of the side a..b (at position pos) that merged edges cover."""
    total = 0.0
    for c in clusters:
        if abs(c["pos"] - pos) <= tol:
            overlap = min(b, c["b"]) - max(a, c["a"])
            if overlap > 0:
                total += min(overlap, c["len"] * overlap / max(1.0, c["b"] - c["a"]))
    return min(1.0, total / max(1.0, b - a))


def _rect_has_edges(lab, corners):
    """True when the colour changes clearly across every side of the box (not only where a threshold cut it)."""
    height, width = lab.shape[:2]
    centre = corners.mean(axis=0)
    share = []
    for i in range(4):
        p, q = corners[i], corners[(i + 1) % 4]
        along = q - p
        length = float(np.hypot(*along))
        if length < 4.0:
            return False
        normal = np.array([-along[1], along[0]]) / length
        if float((centre - (p + q) / 2) @ normal) < 0:
            normal = -normal
        t = np.linspace(0.05, 0.95, max(4, int(length / 2.0)))[:, None]
        pts = p + t * along

        def at(offset):
            xy = pts + normal * offset
            x = np.clip(np.rint(xy[:, 0]).astype(int), 0, width - 1)
            y = np.clip(np.rint(xy[:, 1]).astype(int), 0, height - 1)
            return lab[y, x]

        step = (at(3.0) + at(6.0)) / 2 - (at(-3.0) + at(-6.0)) / 2
        share.append(float((np.linalg.norm(step, axis=1) >= 14.0).mean()))
    return min(share) >= 0.45 and float(np.mean(share)) >= 0.65


def _rect_bright_blobs(image, min_side_pct=1.4):
    """White, cream and silver parts (film capacitors, connectors, SMD ICs, tabs) as boxes.

    A print line along one side hides that side from the line search, but the part
    itself is a bright, colourless patch on a coloured board. Bright colourless pixels
    are opened to cut thin print lines and leads, and each patch that fills a rotated
    rectangle and is not cut by the picture border becomes a box.

    A second pass leaves out the brightest pixels (glare, white walls and tables), so a
    large white body does not merge with the bright surface it lies on. A patch there
    that hangs on a tail of board is cut back to the rows and columns that are as wide as
    the patch. Boxes of this pass that are big are returned with True: they are whole
    bodies (connectors) and the pieces the line search found inside them are not kept.
    """
    height, width = image.shape[:2]
    diag = math.sqrt(height * width)
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0.8), cv2.COLOR_BGR2LAB).astype(np.float32)
    light = lab[:, :, 0] * (100.0 / 255.0)
    colourless = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0) <= 14.0
    k_open = max(3, int(round(0.0045 * diag)) | 1)
    k_close = max(5, int(round(0.008 * diag)) | 1)
    smin = min_side_pct / 100.0 * diag
    found = []
    for cap in (None, 90.0):
        bright = (light >= 55.0) & colourless if cap is None else (light >= 55.0) & (light <= cap) & colourless
        mask = bright.astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_open, k_open)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_close, k_close)))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < smin * smin:
                continue
            x, y, w0, h0 = cv2.boundingRect(contour)
            if x <= 1 or y <= 1 or x + w0 >= width - 1 or y + h0 >= height - 1:
                continue  # a patch cut by the border is the table or a wall, not a part
            centre, (w, h), angle = cv2.minAreaRect(contour)
            if min(w, h) >= smin and max(w, h) <= 0.4 * diag and max(w, h) / min(w, h) <= 6.0:
                fill = area / (w * h)
                solid = area / max(1.0, cv2.contourArea(cv2.convexHull(contour)))
                if fill >= 0.8 and solid >= 0.9:
                    body = cap is not None and min(w, h) >= 5.0 * smin
                    corners = cv2.boxPoints((centre, (w, h), angle)).astype(np.float64)
                    if cap is None or (body and _rect_has_edges(lab, corners)):
                        found.append((corners, body))
                    continue
            if cap is None or area < 6.0 * smin * smin:
                continue
            if area / max(1.0, cv2.contourArea(cv2.convexHull(contour))) >= 0.9:
                continue  # a convex patch (a coin, a wall) has no tail to cut off
            patch = np.zeros((h0, w0), np.uint8)
            cv2.drawContours(patch, [contour - [x, y]], -1, 1, -1)
            rows = patch.sum(axis=1).astype(np.float64)
            rows_ok = np.nonzero(rows >= 0.75 * rows.max())[0]
            run = max(np.split(rows_ok, np.nonzero(np.diff(rows_ok) > 1)[0] + 1), key=len)
            band = patch[run[0]:run[-1] + 1]
            cols = band.sum(axis=0).astype(np.float64)
            cols_ok = np.nonzero(cols >= 0.75 * cols.max())[0]
            span = max(np.split(cols_ok, np.nonzero(np.diff(cols_ok) > 1)[0] + 1), key=len)
            core = band[:, span[0]:span[-1] + 1]
            ch, cw = core.shape
            if (min(ch, cw) >= 5.0 * smin and max(ch, cw) <= 0.4 * diag and max(ch, cw) / min(ch, cw) <= 6.0
                    and core.mean() >= 0.9 and ch * cw >= 0.35 * area):
                left, top = x + int(span[0]), y + int(run[0])
                corners = np.array([[left, top], [left + cw, top], [left + cw, top + ch], [left, top + ch]], np.float64)
                if _rect_has_edges(lab, corners):
                    found.append((corners, True))
    return found


def detect_rect_parts(image, min_side_pct=1.4, max_parts=60):
    """Rectangular parts (ICs, connectors, capacitor boxes, labels) of a photographed object.

    A part's outline is rarely a closed edge in the edge map: pins, shadows and glare
    break it. The straight line segments are found instead (LSD), merged into long
    horizontal and vertical edges (along the dominant direction of the picture), and
    every pair of horizontal edges with vertical edges between them is a candidate box.
    Bright colourless patches (white and cream parts) are added as boxes too.
    A candidate is kept when its four sides are backed by edges and the colour changes
    across each side in a consistent way (or, for a dark body with pins, strongly on
    every side with a uniform inside). Returns ``(label, polygon, bbox)`` items.
    """
    if image.ndim != 3:
        return []
    height, width = image.shape[:2]
    diag = math.sqrt(height * width)
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0.8)
    lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32), (3, 3), 0.8)
    segs = _rect_segments(gray)
    min_len = 0.012 * diag
    if len(segs) == 0:
        return []
    theta = _rect_axis(segs, 2 * min_len)
    rad = math.radians(theta)
    eu = np.array([math.cos(rad), math.sin(rad)])
    ev = np.array([-math.sin(rad), math.cos(rad)])
    p1, p2 = segs[:, :2], segs[:, 2:]
    u1, v1, u2, v2 = p1 @ eu, p1 @ ev, p2 @ eu, p2 @ ev
    length = np.hypot(u2 - u1, v2 - v1)
    angle = np.degrees(np.arctan2(v2 - v1, u2 - u1)) % 180.0
    horizontal, vertical = [], []
    for i in np.nonzero(length >= min_len)[0]:
        if angle[i] < 9.0 or angle[i] > 171.0:
            horizontal.append(((v1[i] + v2[i]) / 2, min(u1[i], u2[i]), max(u1[i], u2[i]), length[i]))
        elif abs(angle[i] - 90.0) < 9.0:
            vertical.append(((u1[i] + u2[i]) / 2, min(v1[i], v2[i]), max(v1[i], v2[i]), length[i]))
    tol = max(2.0, 0.003 * diag)
    gap = 0.03 * diag
    hor = _rect_clusters(horizontal, tol, gap, min_len)
    ver = _rect_clusters(vertical, tol, gap, min_len)
    # a cluttered picture has thousands of edges; the longest ones carry the boxes
    hor = sorted(sorted(hor, key=lambda c: -(c["b"] - c["a"]))[:700], key=lambda c: c["pos"])
    ver = sorted(ver, key=lambda c: -(c["b"] - c["a"]))[:700]

    def at(u, v):
        x = np.clip(np.rint(u * eu[0] + v * ev[0]).astype(int), 0, width - 1)
        y = np.clip(np.rint(u * eu[1] + v * ev[1]).astype(int), 0, height - 1)
        return lab[y, x]

    def side(fixed, lo, hi, across_v, inward):
        t = np.linspace(lo + 1, hi - 1, max(4, int((hi - lo) / 2.0)))
        if across_v:
            ins = (at(t, fixed + inward * 3.0) + at(t, fixed + inward * 6.0)) / 2
            out = (at(t, fixed - inward * 3.0) + at(t, fixed - inward * 6.0)) / 2
        else:
            ins = (at(fixed + inward * 3.0, t) + at(fixed + inward * 6.0, t)) / 2
            out = (at(fixed - inward * 3.0, t) + at(fixed - inward * 6.0, t)) / 2
        return ins - out

    smin, smax = min_side_pct / 100.0 * diag, 0.4 * diag
    boxes = []
    for i, top in enumerate(hor):
        for bottom in hor[i + 1:]:
            h = bottom["pos"] - top["pos"]
            if h < smin:
                continue
            if h > smax:
                break
            lo, hi = max(top["a"], bottom["a"]), min(top["b"], bottom["b"])
            if hi - lo < 0.6 * min(top["b"] - top["a"], bottom["b"] - bottom["a"]) or hi - lo < smin:
                continue
            lefts, rights = {round(lo, 1)}, {round(hi, 1)}
            for c in ver:
                if min(c["b"], bottom["pos"]) - max(c["a"], top["pos"]) < 0.5 * h:
                    continue
                if lo - 0.02 * diag <= c["pos"] <= hi - smin:
                    lefts.add(round(c["pos"], 1))
                if lo + smin <= c["pos"] <= hi + 0.02 * diag:
                    rights.add(round(c["pos"], 1))
            vt, vb = top["pos"], bottom["pos"]
            for ul in lefts:
                for ur in rights:
                    w = ur - ul
                    if w < smin or w > smax or max(w, h) / min(w, h) > 5.0:
                        continue
                    sup = [_rect_support(hor, vt, ul, ur, 2 * tol), _rect_support(hor, vb, ul, ur, 2 * tol),
                           _rect_support(ver, ul, vt, vb, 2 * tol), _rect_support(ver, ur, vt, vb, 2 * tol)]
                    if sum(x >= 0.45 for x in sup) < 2 or float(np.mean(sup)) < 0.6:
                        continue
                    sides = (side(vt, ul, ur, True, +1), side(vb, ul, ur, True, -1),
                             side(ul, vt, vb, False, +1), side(ur, vt, vb, False, -1))
                    allv = np.vstack(sides)
                    med = np.median(allv, axis=0)
                    strength = float(np.linalg.norm(med))
                    mag = [float((np.linalg.norm(sv, axis=1) >= 14.0).mean()) for sv in sides]
                    consistent = None
                    if strength >= 18.0:
                        unit = med / strength
                        consistent = [float(((sv @ unit) >= 8.0).mean()) for sv in sides]
                        if min(consistent) < 0.8:
                            consistent = None
                    if consistent is not None:
                        # the same colour change on every side: the part against its surroundings
                        if strength < 42.0:
                            continue
                        quality = float(np.mean(consistent))
                    else:
                        # a body with pins or shadows: strong change on every side, uniform inside
                        if min(mag) < 0.75 or (w < 2.5 * smin and h < 2.5 * smin):
                            continue
                        uu, vv = np.meshgrid(np.linspace(ul + 0.2 * w, ur - 0.2 * w, 14),
                                             np.linspace(vt + 0.2 * h, vb - 0.2 * h, 14))
                        pixels = at(uu.ravel(), vv.ravel())
                        near = np.linalg.norm(pixels - np.median(pixels, axis=0), axis=1) <= 22.0
                        strength = float(np.median(np.linalg.norm(allv, axis=1)))
                        if float(near.mean()) < 0.8 or strength < 38.0:
                            continue
                        quality = float(np.mean(mag))
                    corners = np.array([ul * eu + vt * ev, ur * eu + vt * ev, ur * eu + vb * ev, ul * eu + vb * ev])
                    boxes.append((quality + float(np.mean(sup)) + strength / 200.0, corners, False))
    # patches the line search did not outline; a copy of a box it found ranks below it
    boxes.extend((1.5, corners, body) for corners, body in _rect_bright_blobs(image, min_side_pct))
    boxes.sort(key=lambda b: -b[0])
    polys = [b[1] for b in boxes]
    bodies = [b[2] for b in boxes]
    areas = [cv2.contourArea(p.astype(np.float32)) for p in polys]
    bbox = [(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in polys]

    def inside_share(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))

    drop = set()
    for i in range(len(polys)):
        if bodies[i]:
            # a whole body: the pieces the line search found inside it are not parts of their own
            drop.update(j for j in range(len(polys)) if j != i and not bodies[j] and areas[j] < areas[i]
                        and inside_share(bbox[j], bbox[i]) >= 0.6)
            continue
        parts = [j for j in range(len(polys)) if j != i and areas[j] < 0.7 * areas[i]
                 and inside_share(bbox[j], bbox[i]) >= 0.6]
        if len(parts) >= 2:
            drop.add(i)  # a box that only encloses several others
            continue
        inner = [j for j in range(len(polys)) if j != i and areas[j] < 0.7 * areas[i]
                 and bbox[j][0] >= bbox[i][0] - 3 and bbox[j][1] >= bbox[i][1] - 3
                 and bbox[j][2] <= bbox[i][2] + 3 and bbox[j][3] <= bbox[i][3] + 3]
        if len(inner) >= 2:
            mask = np.zeros((height, width), np.uint8)
            for j in inner:
                cv2.fillPoly(mask, [np.rint(polys[j]).astype(np.int32)], 1)
            if mask.sum() >= 0.6 * areas[i]:
                drop.add(i)
    for i in range(len(polys)):
        # the dark gap between two parts that sit side by side (or one above the other)
        w, h = bbox[i][2] - bbox[i][0], bbox[i][3] - bbox[i][1]
        for axis in (0, 1):
            before = [j for j in range(len(polys)) if j != i and areas[j] > areas[i]
                      and abs(bbox[j][axis + 2] - bbox[i][axis]) <= 6.0
                      and min(bbox[j][3 - axis], bbox[i][3 - axis]) - max(bbox[j][1 - axis], bbox[i][1 - axis])
                      >= 0.7 * (h if axis == 0 else w)]
            after = [j for j in range(len(polys)) if j != i and areas[j] > areas[i]
                     and bbox[i][axis] <= bbox[j][axis] <= bbox[i][axis + 2] + 6.0
                     and min(bbox[j][3 - axis], bbox[i][3 - axis]) - max(bbox[j][1 - axis], bbox[i][1 - axis])
                     >= 0.7 * (h if axis == 0 else w)]
            if before and after:
                drop.add(i)
    kept = []
    for i in range(len(polys)):
        if i not in drop and all(_iou(bbox[i], bbox[k]) <= 0.5 for k in kept):
            kept.append(i)
    # a small box that lies inside a bigger one is a detail of that part (a bright patch on a capacitor)
    kept = [i for i in kept if not any(k != i and areas[i] <= 0.5 * areas[k] and inside_share(bbox[i], bbox[k]) >= 0.85
                                       for k in kept)]
    shapes = []
    for i in kept[:max_parts]:
        x1, y1, x2, y2 = bbox[i]
        w, h = np.linalg.norm(polys[i][1] - polys[i][0]), np.linalg.norm(polys[i][3] - polys[i][0])
        label = "square" if max(w, h) / max(1e-9, min(w, h)) < 1.12 else "rectangle"
        shapes.append((label, polys[i].astype(np.float64), (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))))
    return shapes


def _nested_in(inner, outer, inside=0.9, fill=0.45):
    """True when box ``inner`` lies (almost) inside ``outer`` and fills much of it."""
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    big = (outer[2] - outer[0]) * (outer[3] - outer[1])
    return area > 0 and ix * iy >= inside * area and area >= fill * big


def _iou(a, b):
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