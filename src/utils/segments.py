"""Line segments: merging collinear pieces, replacing the two edges of one painted stroke by
its centre line, merging near-parallel duplicates and dropping lines that only trace the
border of the picture.
"""

import math

import numpy as np

from .common import _EPS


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