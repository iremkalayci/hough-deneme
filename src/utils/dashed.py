"""Dashed (or solid) straight lines and dashed circles, found dash by dash.
"""

import math

import cv2
import numpy as np

from .common import _circle_through, _fit_circle, _get
from .circles import _arc_stats, _stands_out_from_rings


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
        for i, direction in zip(pair_i[seeds], link[seeds]):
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