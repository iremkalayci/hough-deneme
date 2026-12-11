"""Edge map preparation: noise-aware denoising, local-contrast equalisation and Canny
thresholds taken from the image itself, bundled in ``EdgeData`` for every detector.
"""

import cv2
import numpy as np

from .common import _EPS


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
            except (cv2.error, AttributeError) as error:
                # An empty mask would reject every line without a word; say what is missing.
                raise RuntimeError(
                    "Line verification needs OpenCV's LineSegmentDetector (LSD), "
                    "which this OpenCV build does not provide: {}".format(error)) from error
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