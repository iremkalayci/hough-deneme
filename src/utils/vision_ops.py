"""The detection engines of the Hough Transform capsule, as the executor sees them.

Every executor is a thin wrapper around the functions re-exported here, so the algorithms
can be tested without the NovaVision runtime. The code behind them is split by topic:

Hough core (nothing here knows about roads, boards or cells)
    common      shared circle / curve geometry and the settings lookup
    edges       edge map: noise-aware denoising, local contrast, self-calibrated Canny
    segments    merging and filtering of line segments
    lines       straight lines (standard Hough accumulator as seed generator, then verified)
    dashed      dashed lines and dashed circles, dash by dash
    circles     circles and concentric rings
    ellipses    ellipses
    shapes      closed contours (rectangle, square, ellipse ...)
    overlaps    which detection explains which (line on a rim, circle made of lines ...)

Extensions on top of the core (each is switched by its own setting)
    lanes       road lane markings (paint, not edges)
    crosswalks  pedestrian crossings
    small_round cells, beads, pills
    board_parts round and rectangular parts of a photographed board

Shared design
-------------
* ``prepare_edges`` turns a grayscale frame into an ``EdgeData`` bundle:
  noise-aware denoising, local-contrast equalisation, and Canny thresholds
  derived from the image itself (no fixed 50/150).
* Candidates come from a Hough accumulator (lines, circles) or from edge
  fragments (ellipses, partial arcs). Every candidate is then *verified*
  against the edge map with a gradient-orientation test and least-squares
  refined, because accumulator peaks alone are what create false detections.
* Sizes scale with the shorter image side ``D`` so one setting works for small and
  large frames; the user's settings arrive as ``cfg`` (see the executors). A few
  pixel-level constants (dash gap, fit tolerances) are absolute and are meant for the
  working size of at most 1280 px.
"""

from .segments import drop_border_lines, merge_close_parallel
from .edges import prepare_edges
from .lines import detect_lines
from .dashed import detect_dashed
from .circles import detect_circles, detect_concentric_circles
from .ellipses import detect_ellipses
from .shapes import detect_shapes, refine_round_shapes
from .overlaps import drop_circles_on_lines, drop_lines_on_circles, drop_lines_on_rims, iou, merge_circles, nested_in
from .lanes import detect_lanes, paint_base
from .crosswalks import detect_crosswalks
from .small_round import detect_small_round_tiled
from .board_parts import detect_rect_parts, detect_round_objects

__all__ = [
    "detect_circles",
    "detect_concentric_circles",
    "detect_crosswalks",
    "detect_dashed",
    "detect_ellipses",
    "detect_lanes",
    "detect_lines",
    "detect_rect_parts",
    "detect_round_objects",
    "detect_shapes",
    "detect_small_round_tiled",
    "drop_border_lines",
    "drop_circles_on_lines",
    "drop_lines_on_circles",
    "drop_lines_on_rims",
    "iou",
    "merge_circles",
    "merge_close_parallel",
    "nested_in",
    "paint_base",
    "prepare_edges",
    "refine_round_shapes",
]