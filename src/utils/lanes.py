"""Road lane markings (painted lines on asphalt).

Not a Hough detector. Painted markings are looked for directly (a thin strip that is much
brighter than the road around it, white or yellow, with smooth dark road on its sides), not
in the edge map, so dashes and the pole, tree or sky edges around a road do not mix. A lane
is one long strip or a chain of collinear dashes; a picture is a "road" only when at least
two lanes meet at a common vanishing point ahead.
"""

import math

import cv2
import numpy as np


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


def _dash_cut_by_border(lanes, strips, mask, value, sat, texture, height, dim):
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


def _extend_to_horizon(lanes, height, vp=None):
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
            road = _extend_to_horizon(road, height, meeting)
        road = _extend_to_border(road, width, height, dim)
        road = _dash_cut_by_border(road, strips, mask, value, sat, texture, height, dim)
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