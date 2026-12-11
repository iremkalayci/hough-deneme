"""Straight lines (also the solid part of broken and dashed lines). A standard Hough
accumulator proposes candidates; each one is refitted on the edge pixels, checked for
gradient direction and against the line segment detector, extended and merged.
"""

import math

import cv2
import numpy as np

from .common import _EPS, _get
from .segments import _merge_stroke_edges, merge_segments
from .edges import _stroke_width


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
    cos_limit = math.cos(math.radians(25.0))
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