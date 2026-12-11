"""Parts of a photographed object that no closed edge shows: round objects seen by their
colour step, and rectangular parts (ICs, connectors, capacitor boxes, labels).
"""

import math

import cv2
import numpy as np

from .overlaps import iou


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
        if i not in drop and all(iou(bbox[i], bbox[k]) <= 0.5 for k in kept):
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