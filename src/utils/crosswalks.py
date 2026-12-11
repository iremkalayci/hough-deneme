"""Pedestrian crossings (zebra stripes, dashed crossing lines), found from the same paint
measures as the lane markings.
"""

import math

import cv2
import numpy as np

from .lanes import (
    _axis_turn,
    _beside_road,
    _dash_chains,
    _dash_on_road,
    _fit_through,
    _paint_mask,
    _paint_strips,
    paint_base,
)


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


def _detect_crosswalks_at_size(frame, base=None, stats=None, dashed=True):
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
                return float(steps.min())
            pitch_a, pitch_b = pitch(inner_a), pitch(inner_b)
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


def detect_crosswalks(frame, base=None, dashed=True):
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
        return _detect_crosswalks_at_size(frame, base, None, dashed)
    found = []
    stats = {}
    for side in _CROSSWALK_SIDES:
        scale = side / float(min(height, width))
        size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        results = [([(x / scale, y / scale) for x, y in polygon], count)
                   for polygon, count in _detect_crosswalks_at_size(resized, None, stats, dashed)]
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