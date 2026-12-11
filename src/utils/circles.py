"""Circles (full, broken and partial arcs): Hough voting, then verification on the edge map,
plus rings that share a centre (bearing, washer, hub).
"""

import math

import cv2
import numpy as np

from .common import _EPS, _duplicate_circle, _get, _refine_circle, _supported_samples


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