"""Small, dense round objects (cells, beads, pills): found by their dark rims, also when
they touch or overlap.
"""

import math

import cv2
import numpy as np

from .common import _EPS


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