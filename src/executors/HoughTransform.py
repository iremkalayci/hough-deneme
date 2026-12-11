import collections
import os
import sys
import threading

import re

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "../../../../"))

from sdks.novavision.src.media.image import Image
from sdks.novavision.src.base.capsule import Capsule
from sdks.novavision.src.base.model import BoundingBox

from capsules.HoughTransform.src.models.PackageModel import Detection, PackageModel
from capsules.HoughTransform.src.utils.response import build_response
from capsules.HoughTransform.src.utils import vision_ops


LANE_MIN_SIDE = 640
LANE_MAX_SIDE = 1000
MAX_WORKING_SIDE = 1280

# Video: results of the last full searches, kept per task, settings and picture size.
_FRAME_CACHE = collections.OrderedDict()
_FRAME_LOCK = threading.Lock()
_FRAME_CACHE_SIZE = 16

LINE_COLOR = (0, 0, 255)
CIRCLE_COLOR = (0, 200, 0)
ELLIPSE_COLOR = (255, 0, 255)
SHAPE_COLOR = (255, 160, 0)
DASHED_COLOR = (0, 140, 255)
CROSSWALK_COLOR = (0, 255, 255)

# classId used in the detection output
CLASS_IDS = {"line": 0, "circle": 1, "ellipse": 2, "dashed_line": 4, "crosswalk": 5}
SHAPE_CLASS_ID = 3

# Largest median angle (degrees) between a detected line and its own edge directions.
LINE_ANGLE_DEV_DEG = 5.0

TASKS = ("LineDetection", "CircleDetection", "NoiseDetection", "BrokenDetection",
         "PartialEdgeDetection", "EllipseDetection", "ShapeDetection")


class HoughTransform(Capsule):
    def __init__(self, request, bootstrap):
        super().__init__(request, bootstrap)

        self.request.model = PackageModel(**self.request.data)

        self.image = self.request.get_param("inputImage")
        # optional region mask (e.g. the road a segmentation model found): detections outside it are dropped
        self.mask = self.request.get_param("inputMask")
        self.detections = []

    def _user_settings(self):
        """Values of the active executor's fields, keyed like ``settings.DEFAULTS``."""
        configs = self.request.model.configs.executor.value.value.configs
        values = {}
        for name in type(configs).model_fields if hasattr(type(configs), "model_fields") \
                else configs.__fields__:
            field = getattr(configs, name, None)
            if field is not None and hasattr(field, "value"):
                values[re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()] = field.value
        return values

    @staticmethod
    def bootstrap(config: dict) -> dict:
        return {}

    @staticmethod
    def _to_gray(frame):
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input image is empty or invalid.")

        if frame.dtype != np.uint8:
            raise ValueError("Input image must use uint8 pixel values.")

        if frame.ndim == 2:
            return frame

        if frame.ndim == 3 and frame.shape[2] == 1:
            return frame[:, :, 0]

        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame.ndim == 3 and frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)

        raise ValueError("Expected a grayscale, BGR, or BGRA image.")

    @staticmethod
    def _prepare_frame(frame):
        """Convert supported NovaVision numeric frames to OpenCV's uint8 format."""
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input image is empty or invalid.")
        if frame.dtype == np.uint8:
            return frame, False

        if np.issubdtype(frame.dtype, np.floating):
            if not np.all(np.isfinite(frame)):
                raise ValueError("Input image contains NaN or infinite pixel values.")
            minimum = float(np.min(frame))
            maximum = float(np.max(frame))
            if minimum < 0 or maximum > 255:
                raise ValueError(
                    "Floating-point input pixels must be in [0, 1] or [0, 255]; "
                    "received range [{}, {}].".format(minimum, maximum)
                )
            normalized = maximum <= 1.0
            scale = 255.0 if normalized else 1.0
            frame_u8 = np.rint(frame * scale).astype(np.uint8)
            return frame_u8, normalized

        if np.issubdtype(frame.dtype, np.integer):
            minimum = int(np.min(frame))
            maximum = int(np.max(frame))
            if minimum < 0 or maximum > 255:
                raise ValueError(
                    "Integer input pixels must be in [0, 255]; received range "
                    "[{}, {}].".format(minimum, maximum)
                )
            return frame.astype(np.uint8), False

        raise ValueError(
            "Unsupported input image dtype '{}'; expected uint8 or floating-point "
            "pixels in [0, 1] or [0, 255].".format(frame.dtype)
        )

    @staticmethod
    def _restore_frame_dtype(output, source_frame, normalized):
        """Return annotations in the input frame's dtype and numeric range."""
        if source_frame.dtype == np.uint8:
            return output
        restored = output.astype(source_frame.dtype)
        if normalized:
            restored /= 255.0
        return restored

    @staticmethod
    def _to_color(frame):
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] == 1:
            return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
        return frame[:, :, :3].copy()

    def _make_detection(self, class_id, label, bounds):
        left, top, right, bottom = bounds
        return Detection(
            boundingBox=BoundingBox(
                left=float(left),
                top=float(top),
                width=float(max(1, right - left)),
                height=float(max(1, bottom - top)),
            ),
            # Hough's accumulator threshold is not a calibrated confidence.
            confidence=None,
            classId=class_id,
            classLabel=label,
            imgUID=self._current_image_uid,
        )

    @staticmethod
    def _image_uid(processed_image, source_image):
        """Read the image UID without confusing it with Capsule.uID."""
        for image in (processed_image, source_image):
            if isinstance(image, dict):
                image_uid = image.get("uID")
            else:
                image_uid = getattr(image, "uID", None)
            if image_uid is not None:
                return image_uid
        raise ValueError(
            "The processed image does not expose its NovaVision uID; "
            "cannot create correctly associated detections."
        )

    # ------------------------------------------------------------------
    # Task pipelines. Each returns lines (N,4), circles (M,3),
    # ellipses [((cx,cy),(w,h),angle)] and shapes [(label, polygon, bbox)].
    # ------------------------------------------------------------------

    def analyze(self, gray, cfg=None):
        """Run the pipeline of the active task on a grayscale uint8 frame.

        ``cfg`` holds the task's settings (see ``settings.DEFAULTS``); when it
        is omitted the defaults are used.
        """
        task = self.task
        if task not in TASKS:
            raise ValueError("Unsupported Hough detection task: {!r}".format(task))
        cfg = dict(cfg or {})
        empty_circles = np.empty((0, 3))
        lines, circles, ellipses, shapes = np.empty((0, 4)), empty_circles, [], []

        ed = vision_ops.prepare_edges(
            gray,
            strong_denoise=(task == "NoiseDetection"),
            sensitivity=cfg.get("edge_sensitivity_pct", 100.0),
            denoise_strength=cfg.get("denoise_strength_pct", 100.0),
        )

        if task == "BrokenDetection":
            # Dash-level detection: every dash is found as a blob, then dashes are
            # chained into lines and circles. Solid circles are added as well.
            lines, dashed_circles = vision_ops.detect_dashed(ed, cfg=cfg)
            circles = vision_ops.merge_circles(
                vision_ops.detect_circles(ed, "full", fast=True), dashed_circles)
            # Solid strokes that touch other strokes form one big blob and have no
            # separate dashes; look for them in the edges the dashes do not explain.
            rest = ed.without_lines(lines, width=max(6.0, 0.012 * ed.dimension))
            rest = rest.without_circles(circles, tolerance=max(6.0, 0.012 * ed.dimension))
            solid_lines = vision_ops.detect_lines(rest, broken=False, cfg=cfg)
            if len(solid_lines):
                lines = np.vstack((np.asarray(lines).reshape(-1, 4), solid_lines))
            # The two sides of one strip (a mortar joint) are one line, and the
            # edge of the picture itself is not a line.
            # (A line that crosses a longer one at a few degrees and stays within
            # a strip's width of it is the same strip found twice.)
            lines = vision_ops.merge_close_parallel(lines, 0.03 * ed.dimension, angle_tolerance_deg=10.0, min_overlap=0.25)
            lines = np.rint(lines).astype(np.int32)
            lines = vision_ops.drop_border_lines(lines, ed.width, ed.height, max(3.0, 0.01 * ed.dimension))
        elif task in ("LineDetection", "NoiseDetection", "PartialEdgeDetection"):
            broken = task in ("BrokenDetection", "PartialEdgeDetection")
            # Explain away clear circles first, so rim chords are not reported as lines.
            solid = vision_ops.detect_circles(ed, "full")
            # Partial edges reuse the broken-line gap rules (fixed: they are part of
            # what makes an edge "partial", not a user preference).
            line_cfg = cfg
            if task in ("LineDetection", "NoiseDetection"):
                # Edge pixels of a real line all point the same way; in texture
                # (leaves, tyre treads) lines only line up by chance and scatter.
                line_cfg = dict(cfg, max_angle_dev_deg=LINE_ANGLE_DEV_DEG)
            elif task == "PartialEdgeDetection":
                # A long hidden stretch is believable on a clean drawing (few edges,
                # 40 % of the frame may be bridged). In a textured frame random
                # edges line up by chance, so both the bridge and the allowed
                # emptiness shrink as the edge map gets denser.
                density = ed.count / float(ed.width * ed.height)
                busy = min(1.0, max(0.0, (density - 0.015) / 0.025))
                line_cfg = dict(cfg, min_dash_fill_pct=22.0 + 23.0 * busy,
                                # gaps nothing hides: at most 12.5 %; a stretch that
                                # is hidden may be longer (less so in a busy image)
                                max_gap_pct=12.5,
                                occluded_max_gap_pct=40.0 - 36.0 * busy,
                                # Edge pixels of a real line all point the same way
                                # (within a few degrees); texture scatters. A stretch
                                # is only skipped when something hides it.
                                max_angle_dev_deg=5.0, occluded_gaps_only=1.0)
            lines = vision_ops.detect_lines(ed.without_circles(solid), broken=broken, cfg=line_cfg)
            if task in ("LineDetection", "NoiseDetection") and len(lines):
                # Both sides of one strip (a mortar joint, a thick stroke) are one
                # line, and a line that crosses a longer one at a few degrees within
                # a strip's width of it is the same strip found twice.
                lines = vision_ops.merge_close_parallel(
                    lines, 0.03 * ed.dimension, angle_tolerance_deg=10.0, min_overlap=0.25)
                lines = np.rint(lines).astype(np.int32)
                # The edge of the picture itself is not a line.
                lines = vision_ops.drop_border_lines(
                    lines, ed.width, ed.height, max(3.0, 0.01 * ed.dimension))
            circles = solid
            if task in ("BrokenDetection", "PartialEdgeDetection"):
                mode = "broken" if task == "BrokenDetection" else "partial"
                extra = vision_ops.detect_circles(ed.without_circles(solid), mode, cfg=cfg)
                # Chords of dashed rims / arcs are not lines; circles that merely
                # trace a straight line are not circles.
                lines = vision_ops.drop_lines_on_circles(lines, extra)
                lines = vision_ops.drop_lines_on_rims(ed, lines, vision_ops.merge_circles(solid, extra))
                extra = vision_ops.drop_circles_on_lines(ed, extra, lines)
                circles = vision_ops.merge_circles(solid, extra)
            if task == "LineDetection":
                circles = empty_circles
            if task == "NoiseDetection":
                solid = vision_ops.detect_circles(ed, "full", cfg=cfg)
                circles = solid
        elif task == "CircleDetection":
            circles = vision_ops.detect_circles(ed, "full", cfg=cfg)
            circles = vision_ops.detect_concentric_circles(ed, circles, cfg=cfg)
        elif task == "EllipseDetection":
            ellipses = vision_ops.detect_ellipses(ed, cfg=cfg)
        elif task == "ShapeDetection":
            shapes = vision_ops.detect_shapes(ed, cfg=cfg)
            if any(item[0] in ("circle", "ellipse") for item in shapes):
                shapes = vision_ops.refine_round_shapes(
                    shapes, vision_ops.detect_circles(ed, "full"), vision_ops.detect_ellipses(ed))

        if len(lines) and len(circles):
            lines = vision_ops.drop_lines_on_circles(lines, circles)
            circles = vision_ops.drop_circles_on_lines(ed, circles, lines)
        return lines, circles, ellipses, shapes

    def _add_colour_shapes(self, frame, size, shapes, cfg):
        """Add shapes that only differ from the background by colour.

        A yellow shape on a light grey page has almost the same brightness as
        the page, so the grayscale edge map misses it. The colourfulness of each
        pixel (max - min of the channels) shows it clearly, so the detector runs
        a second time on that image and keeps the shapes the first pass missed.
        """
        if frame.ndim != 3 or frame.shape[2] < 3:
            return shapes
        colour = frame[:, :, :3].max(axis=2).astype(np.int16) - frame[:, :, :3].min(axis=2)
        colour = np.clip(colour, 0, 255).astype(np.uint8)
        if int(colour.max()) < 40:
            return shapes
        colour = cv2.resize(colour, (size[1], size[0]), interpolation=cv2.INTER_AREA)
        extra = self.analyze(colour, cfg)[3]
        merged = list(shapes)
        for item in extra:
            if all(vision_ops._iou(item[2], kept[2]) < 0.5 for kept in merged):
                merged.append(item)
        return merged

    def _add_round_objects(self, frame, size, shapes, cfg):
        """Add round objects (cans, nuts, holes) that have no closed edge outline.

        The edge-based search misses a round part whose rim the edge map breaks up,
        a capacitor on a circuit board for instance. Those are found by the colour
        step across the rim and added when no shape found so far covers them.
        """
        cfg = cfg or {}
        colour = cv2.resize(self._to_color(frame), (size[1], size[0]), interpolation=cv2.INTER_AREA)
        found = vision_ops.detect_round_objects(colour)
        limit = int(cfg.get("max_shapes", 60))
        merged = list(shapes)
        added = 0
        for item in found:
            if added >= limit:
                break
            if all(vision_ops._iou(item[2], kept[2]) < 0.4 and not vision_ops._nested_in(item[2], kept[2], fill=0.5)
                   for kept in merged):
                merged.append(item)
                added += 1
        return merged

    def _add_rect_parts(self, frame, size, shapes, cfg):
        """Add rectangular parts (ICs, connectors, capacitor boxes, labels) the edge map outlines only in pieces.

        The boxes come from merged straight line segments whose four sides each show a
        colour change; a box that overlaps or lies inside a shape found so far is skipped.
        """
        cfg = cfg or {}
        colour = cv2.resize(self._to_color(frame), (size[1], size[0]), interpolation=cv2.INTER_AREA)
        found = vision_ops.detect_rect_parts(colour)
        limit = int(cfg.get("max_shapes", 60))
        merged = list(shapes)
        added = 0
        for item in found:
            if added >= limit:
                break
            if all(vision_ops._iou(item[2], kept[2]) < 0.4 and not vision_ops._nested_in(item[2], kept[2], fill=0.5)
                   and not self._patch_of_box(item, kept) for kept in merged):
                merged.append(item)
                added += 1
        return merged

    @staticmethod
    def _patch_of_box(item, kept):
        """A box at most half the size of a rectangle already found, lying inside it, is a patch on that part."""
        if kept[0] not in ("rectangle", "square"):
            return False
        inner, outer = item[2], kept[2]
        area = (inner[2] - inner[0]) * (inner[3] - inner[1])
        if area <= 0 or area > 0.5 * (outer[2] - outer[0]) * (outer[3] - outer[1]):
            return False
        ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
        iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
        return ix * iy >= 0.85 * area

    @staticmethod
    def _detail_of_part(item, parts):
        """A circle at least four times smaller than the rectangular part it sits in is a detail of that part (a connector cavity)."""
        if item[0] != "circle":
            return False
        box = item[2]
        area = (box[2] - box[0]) * (box[3] - box[1])
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        return any(4.0 * area <= (part[2] - part[0]) * (part[3] - part[1])
                   and part[0] <= cx <= part[2] and part[1] <= cy <= part[3] for part in parts)

    def _add_small_objects(self, gray, scale, circles, ellipses, cfg):
        """Crowds of small round or oval objects (cells, beads) at full resolution.

        The normal search works on a picture of at most ``MAX_WORKING_SIDE`` pixels and
        its smallest radius is a percentage, so objects a few pixels wide disappear.
        When the user sets a pixel limit (Min Radius / Min Axis in px) the original
        picture is searched for regions enclosed by dark rims; the result is returned in
        working-picture coordinates like everything else.
        """
        cfg = cfg or {}
        if self.task == "CircleDetection":
            min_px = float(cfg.get("min_radius_px", 0.0) or 0.0)
            pct = float(cfg.get("min_radius_pct", 1.5))
        elif self.task == "EllipseDetection":
            min_px = float(cfg.get("min_axis_px", 0.0) or 0.0)
            pct = float(cfg.get("min_axis_pct", 5.0))
        else:
            return circles, ellipses
        if min_px <= 0:
            return circles, ellipses
        # Only objects below the percentage limit are new; larger ones were found already.
        big = pct / 100.0 * float(min(gray.shape[:2]))
        if big <= min_px + 1.0:
            return circles, ellipses
        max_px = min(big, max(14.0, 4.0 * min_px))
        if self.task == "CircleDetection":
            small = vision_ops.detect_small_round_tiled(gray, max_px, min_px)
            small = np.asarray(small, dtype=np.float64).reshape(-1, 3)
            big_circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3) / scale if scale != 1.0 \
                else np.asarray(circles, dtype=np.float64).reshape(-1, 3)
            if len(small) and len(big_circles):
                inside = ((small[:, None, 0] - big_circles[None, :, 0]) ** 2
                          + (small[:, None, 1] - big_circles[None, :, 1]) ** 2
                          < big_circles[None, :, 2] ** 2).any(axis=1)
                small = small[~inside]
            if len(small):
                circles = np.vstack((np.asarray(circles, dtype=np.float64).reshape(-1, 3), small * scale))
        else:
            small = vision_ops.detect_small_round_tiled(gray, max_px, min_px, as_ellipses=True)
            ellipses = list(ellipses) + [((cx * scale, cy * scale), (w * scale, h * scale), a)
                                         for (cx, cy), (w, h), a in small]
        return circles, ellipses

    def _road_lanes(self, colour, base, cfg):
        """Lane markings when the picture is a road, else None (the normal search runs).

        Painted lanes are found directly from the paint (white or yellow strips on
        asphalt, dashes chained into one lane each, lanes meeting at a vanishing point),
        so trees, poles and sky around a road give no lines. Line and Noise-Robust Detection
        report the solid lanes only, Broken Line Detection also the dashed ones (``dashed_line``).
        """
        if self.task not in ("LineDetection", "NoiseDetection", "BrokenDetection"):
            return None
        if float((cfg or {}).get("lane_mode", 1.0) or 0.0) < 0.5:
            return None
        # the paint tests are tuned for a frame of 640 to 1000 px: a smaller one is enlarged and a
        # larger one reduced first, so the lanes do not depend on the size of the video
        side = float(max(colour.shape[:2]))
        zoom = min(max(side, LANE_MIN_SIDE), LANE_MAX_SIDE) / side
        if zoom != 1.0:
            resized = cv2.resize(np.ascontiguousarray(colour), None, fx=zoom, fy=zoom,
                                 interpolation=cv2.INTER_CUBIC if zoom > 1.0 else cv2.INTER_AREA)
            lanes = [(x1 / zoom, y1 / zoom, x2 / zoom, y2 / zoom, solid)
                     for x1, y1, x2, y2, solid in vision_ops.detect_lanes(resized, cfg, base=vision_ops.paint_base(resized))]
        else:
            lanes = vision_ops.detect_lanes(colour, cfg, base=base)
        solid = [l[:4] for l in lanes if l[4]]
        dashed = [l[:4] for l in lanes if not l[4]]
        if self.task != "BrokenDetection":
            dashed = []
        if not solid and not dashed:
            return None
        return (np.asarray(solid, dtype=np.float64).reshape(-1, 4),
                np.asarray(dashed, dtype=np.float64).reshape(-1, 4))

    def _search_colour(self, frame, top, size):
        """The colour picture at the working scale (below the search region's top), or None."""
        colour = np.asarray(frame)
        if colour.ndim == 3 and colour.shape[2] >= 3:
            colour = colour[:, :, :3]
        elif colour.ndim == 3:
            colour = colour[:, :, 0]
        if top:
            colour = colour[top:]
        return cv2.resize(np.ascontiguousarray(colour), (size[1], size[0]), interpolation=cv2.INTER_AREA)

    def _crosswalks(self, colour, base, cfg, dashed=True):
        """Pedestrian crossings as ``[(polygon, stripes)]`` in working-scale pixels of the search region."""
        if self.task != "BrokenDetection" or float((cfg or {}).get("crosswalks", 1.0) or 0.0) < 0.5:
            return []
        return vision_ops.detect_crosswalks(colour, cfg, base=base, dashed=dashed)

    @staticmethod
    def _inside_crosswalk(line, polygons):
        """True when most of a line lies inside a crossing (the edges of its stripes are not lines)."""
        x1, y1, x2, y2 = (float(v) for v in line)
        samples = [(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t) for t in np.linspace(0.0, 1.0, 9)]
        for polygon in polygons:
            contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
            inside = sum(1 for p in samples if cv2.pointPolygonTest(contour, p, False) >= 0)
            if inside >= 6:
                return True
        return False

    @staticmethod
    def _background(gray):
        """A tiny picture of the scene, to tell whether the next frame shows the same one."""
        return cv2.resize(gray, (48, 27), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def _same_scene(a, b):
        """Fixed camera: nearly every pixel is as before, only a few (traffic) changed."""
        change = np.abs(a - b)
        return float(np.median(change)) <= 3.0 and float((change > 28).mean()) <= 0.10

    def _search(self, frame, gray, work, top, scale, cfg):
        """Everything the task finds in one frame, in working-scale pixels of the whole picture."""
        dashed = np.empty((0, 4))
        colour = base = None
        wants_lanes = self.task in ("LineDetection", "NoiseDetection", "BrokenDetection") \
            and float((cfg or {}).get("lane_mode", 1.0) or 0.0) >= 0.5
        wants_crossings = self.task == "BrokenDetection" and float((cfg or {}).get("crosswalks", 1.0) or 0.0) >= 0.5
        if wants_lanes or wants_crossings:
            colour = self._search_colour(frame, top, work.shape[:2])
            base = vision_ops.paint_base(colour)
        lanes = self._road_lanes(colour, base, cfg) if wants_lanes else None
        if lanes is not None:
            lines, dashed = lanes
            circles, ellipses, shapes = np.empty((0, 3)), [], []
        else:
            lines, circles, ellipses, shapes = self.analyze(work, cfg)
        # a road seen from the driver's seat (lanes found) has no top-view dashed crossing
        crossings = self._crosswalks(colour, base, cfg, dashed=lanes is None) if wants_crossings else []
        if crossings:
            outlines = [polygon for polygon, _ in crossings]
            lines = np.asarray([l for l in np.asarray(lines, dtype=np.float64).reshape(-1, 4)
                                if not self._inside_crosswalk(l, outlines)]).reshape(-1, 4)
            dashed = np.asarray([l for l in np.asarray(dashed, dtype=np.float64).reshape(-1, 4)
                                 if not self._inside_crosswalk(l, outlines)]).reshape(-1, 4)
            if lanes is None and wants_lanes:
                # a street or a view from above with a crossing in it: the crossing is the
                # result, not the roofs, walls and kerbs round it
                lines = np.empty((0, 4))
        if self.task == "ShapeDetection":
            shapes = self._add_colour_shapes(frame, work.shape[:2], shapes, cfg)
            if float((cfg or {}).get("round_parts", 0.0) or 0.0) >= 0.5:
                shapes = self._add_round_objects(frame, work.shape[:2], shapes, cfg)
            if float((cfg or {}).get("rect_parts", 0.0) or 0.0) >= 0.5:
                before = len(shapes)
                shapes = self._add_rect_parts(frame, work.shape[:2], shapes, cfg)
                parts = [item[2] for item in shapes[before:]]
                shapes = [item for item in shapes if not self._detail_of_part(item, parts)]
        circles, ellipses = self._add_small_objects(gray, scale, circles, ellipses, cfg)
        if top:
            # back to the whole picture (working scale): move everything down by the cut
            dy = top * scale
            lines = np.asarray(lines, dtype=np.float64).reshape(-1, 4) + (0.0, dy, 0.0, dy)
            dashed = np.asarray(dashed, dtype=np.float64).reshape(-1, 4) + (0.0, dy, 0.0, dy)
            circles = np.asarray(circles, dtype=np.float64).reshape(-1, 3) + (0.0, dy, 0.0)
            ellipses = [((cx, cy + dy), size, angle) for (cx, cy), size, angle in ellipses]
            shapes = [(label, np.asarray(poly, dtype=np.float64) + (0.0, dy),
                       (b[0], b[1] + dy, b[2], b[3] + dy)) for label, poly, b in shapes]
            crossings = [(np.asarray(poly, dtype=np.float64) + (0.0, dy), n) for poly, n in crossings]
        return lines, dashed, circles, ellipses, shapes, crossings

    @staticmethod
    def _field(item, name):
        return item.get(name) if isinstance(item, dict) else getattr(item, name, None)

    @classmethod
    def _is_detection(cls, item):
        """A model's detection (outline or box) rather than a mask picture."""
        return item is not None and cls._field(item, "mimeType") is None and (
            cls._field(item, "keyPoints") is not None or cls._field(item, "boundingBox") is not None)

    @classmethod
    def _mask_from_detections(cls, items, size, image_uid=None):
        """Mask picture (rows, cols) from a model's detections: the outline of each one (its key
        points, what a segmentation model gives) is filled, a detection without an outline fills
        its box. Detections that belong to this picture (same imgUID) are used; when none are
        marked as such, all of them are."""
        field = cls._field
        items = [item for item in items if item is not None]
        mine = [item for item in items if image_uid is not None and field(item, "imgUID") == image_uid]
        height, width = size
        canvas = np.zeros((height, width), np.uint8)
        for item in (mine or items):
            points = []
            for point in field(item, "keyPoints") or []:
                x, y = field(point, "cx"), field(point, "cy")
                if x is not None and y is not None:
                    points.append((float(x), float(y)))
            if len(points) >= 3:
                cv2.fillPoly(canvas, [np.round(np.asarray(points)).astype(np.int32)], 255)
                continue
            box = field(item, "boundingBox")
            if box is not None:
                left, top = float(field(box, "left") or 0), float(field(box, "top") or 0)
                right, bottom = left + float(field(box, "width") or 0), top + float(field(box, "height") or 0)
                cv2.rectangle(canvas, (int(round(left)), int(round(top))), (int(round(right)), int(round(bottom))), 255, -1)
        return canvas

    @staticmethod
    def _region_from_mask(mask_value, size):
        """Boolean region (rows, cols) from a mask picture: white (or any non-zero 0/1 value) = look here.

        A segmentation model gives 0/255, 0/1 or a 0..1 probability map, in grey or colour, and
        not always at the size of the picture; all of them are accepted.
        """
        m = np.asarray(mask_value)
        if m.ndim == 3:
            m = m[:, :, :3].max(axis=2) if m.shape[2] >= 3 else m[:, :, 0]
        if m.ndim != 2 or m.size == 0:
            return None
        top = float(m.max())
        if m.dtype.kind == "f" and top <= 1.0:
            region = m > 0.5
        elif top <= 1.0:
            region = m > 0
        else:
            region = m > 127
        region = region.astype(np.uint8)
        height, width = size
        if region.shape != (height, width):
            region = cv2.resize(region, (width, height), interpolation=cv2.INTER_NEAREST)
        # a mask edge is only as exact as the model that drew it: a lane line lying on the
        # boundary of the road still belongs to the road
        tol = max(2, int(round(0.015 * min(height, width))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        return cv2.dilate(region, kernel) > 0

    @staticmethod
    def _keep_in_region(region, inv, lines, dashed, circles, ellipses, shapes, crossings):
        """Only what lies in the region: lines when most of their length does, round and
        closed shapes when their centre does."""
        height, width = region.shape

        def inside(x, y):
            if not (0 <= x < width and 0 <= y < height):
                return None
            return bool(region[int(y), int(x)])

        def line_in(line):
            x1, y1, x2, y2 = (float(v) * inv for v in line)
            hits = total = 0
            for t in np.linspace(0.0, 1.0, 15):
                found = inside(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
                if found is not None:
                    total += 1
                    hits += int(found)
            return total > 0 and hits >= 0.6 * total

        def centre_in(x, y):
            return bool(inside(x * inv, y * inv))

        lines = np.asarray([l for l in np.asarray(lines, dtype=np.float64).reshape(-1, 4) if line_in(l)]).reshape(-1, 4)
        dashed = np.asarray([l for l in np.asarray(dashed, dtype=np.float64).reshape(-1, 4) if line_in(l)]).reshape(-1, 4)
        circles = np.asarray([c for c in np.asarray(circles, dtype=np.float64).reshape(-1, 3)
                              if centre_in(c[0], c[1])]).reshape(-1, 3)
        ellipses = [e for e in ellipses if centre_in(e[0][0], e[0][1])]
        shapes = [item for item in shapes
                  if centre_in((item[2][0] + item[2][2]) / 2.0, (item[2][1] + item[2][3]) / 2.0)]
        crossings = [(poly, n) for poly, n in crossings
                     if centre_in(*np.asarray(poly, dtype=np.float64).reshape(-1, 2).mean(axis=0))]
        return lines, dashed, circles, ellipses, shapes, crossings

    def detect(self, frame, cfg=None, region=None):
        """Detect on ``frame`` (uint8, any channel layout); return annotated BGR + detections.

        ``region`` (boolean, frame size) keeps only what lies in it, see ``_keep_in_region``."""
        gray = self._to_gray(frame)
        height, width = gray.shape[:2]
        scale = min(1.0, MAX_WORKING_SIDE / float(max(height, width)))
        # Search region: rows above Search Region Top (%) are ignored (sky, trees).
        top = 0
        if self.task in ("LineDetection", "BrokenDetection"):
            top = int(round(min(95.0, max(0.0, float((cfg or {}).get("roi_top_pct", 0.0) or 0.0)))
                            / 100.0 * height))
        search = gray[top:] if top else gray
        work = search
        if scale < 1.0:
            work = cv2.resize(search, (max(1, int(round(width * scale))),
                                       max(1, int(round(search.shape[0] * scale)))),
                              interpolation=cv2.INTER_AREA)
        found = None
        reuse = int(float((cfg or {}).get("reuse_frames", 0.0) or 0.0)) \
            if self.task in ("LineDetection", "BrokenDetection") else 0
        if reuse > 0:
            signature = self._background(gray)
            key = (self.task, gray.shape, repr(sorted((cfg or {}).items())))
            with _FRAME_LOCK:
                entry = _FRAME_CACHE.get(key)
                if entry is not None and entry["left"] > 0 and self._same_scene(entry["signature"], signature):
                    entry["left"] -= 1
                    _FRAME_CACHE.move_to_end(key)
                    found = entry["found"]
        if found is None:
            found = self._search(frame, gray, work, top, scale, cfg)
            if reuse > 0:
                with _FRAME_LOCK:
                    _FRAME_CACHE[key] = dict(signature=signature, left=reuse, found=found)
                    _FRAME_CACHE.move_to_end(key)
                    while len(_FRAME_CACHE) > _FRAME_CACHE_SIZE:
                        _FRAME_CACHE.popitem(last=False)
        lines, dashed, circles, ellipses, shapes, crossings = found
        inv = 1.0 / scale
        if region is not None:
            lines, dashed, circles, ellipses, shapes, crossings = self._keep_in_region(
                region, inv, lines, dashed, circles, ellipses, shapes, crossings)

        output = self._to_color(frame)
        detections = []
        thickness = max(2, int(round(min(height, width) / 300)))

        for x1, y1, x2, y2 in np.asarray(lines, dtype=np.float64).reshape(-1, 4):
            x1, y1, x2, y2 = x1 * inv, y1 * inv, x2 * inv, y2 * inv
            cv2.line(output, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))),
                     LINE_COLOR, thickness, cv2.LINE_AA)
            detections.append(self._make_detection(
                CLASS_IDS["line"], "line",
                (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))))

        for x1, y1, x2, y2 in np.asarray(dashed, dtype=np.float64).reshape(-1, 4):
            x1, y1, x2, y2 = x1 * inv, y1 * inv, x2 * inv, y2 * inv
            cv2.line(output, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))),
                     DASHED_COLOR, thickness, cv2.LINE_AA)
            detections.append(self._make_detection(
                CLASS_IDS["dashed_line"], "dashed_line",
                (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))))

        for polygon, stripes in crossings:
            poly = np.rint(np.asarray(polygon, dtype=np.float64) * inv).astype(np.int32)
            cv2.polylines(output, [poly.reshape(-1, 1, 2)], True, CROSSWALK_COLOR, thickness, cv2.LINE_AA)
            label = "crosswalk %d" % stripes
            text_scale = max(0.4, min(height, width) / 900.0)
            text_width = max(1, thickness - 1)
            label_w = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, text_width + 2)[0][0]
            text_origin = (int(min(max(4, poly[:, 0].min()), max(4, width - label_w - 4))),
                           max(14, int(poly[:, 1].min()) - 4))
            cv2.putText(output, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, text_scale,
                        (255, 255, 255), text_width + 2, cv2.LINE_AA)
            cv2.putText(output, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, text_scale,
                        (0, 0, 0), text_width, cv2.LINE_AA)
            detections.append(self._make_detection(
                CLASS_IDS["crosswalk"], "crosswalk",
                (max(0, poly[:, 0].min()), max(0, poly[:, 1].min()),
                 min(width, poly[:, 0].max()), min(height, poly[:, 1].max()))))

        for cx, cy, r in np.asarray(circles, dtype=np.float64).reshape(-1, 3):
            cx, cy, r = cx * inv, cy * inv, r * inv
            # Small objects (cells) get a thin outline and dot, so they stay readable.
            thin = r < 4 * thickness
            line_width = max(1, int(r // 4)) if thin else thickness
            dot = max(1, int(r // 5)) if thin else max(2, thickness)
            cv2.circle(output, (int(round(cx)), int(round(cy))), int(round(r)),
                       CIRCLE_COLOR, line_width, cv2.LINE_AA)
            cv2.circle(output, (int(round(cx)), int(round(cy))), dot,
                       CIRCLE_COLOR, -1, cv2.LINE_AA)
            detections.append(self._make_detection(
                CLASS_IDS["circle"], "circle",
                (max(0, cx - r), max(0, cy - r), min(width, cx + r), min(height, cy + r))))

        for (cx, cy), (w, h), angle in ellipses:
            cx, cy, w, h = cx * inv, cy * inv, w * inv, h * inv
            small = min(w, h) < 8 * thickness
            cv2.ellipse(output, ((cx, cy), (w, h), angle), ELLIPSE_COLOR,
                        1 if small else thickness, cv2.LINE_AA)
            box = cv2.boxPoints(((cx, cy), (w, h), angle))
            detections.append(self._make_detection(
                CLASS_IDS["ellipse"], "ellipse",
                (max(0, box[:, 0].min()), max(0, box[:, 1].min()),
                 min(width, box[:, 0].max()), min(height, box[:, 1].max()))))

        for label, polygon, (bx1, by1, bx2, by2) in shapes:
            poly = np.rint(np.asarray(polygon, dtype=np.float64) * inv).astype(np.int32)
            cv2.polylines(output, [poly.reshape(-1, 1, 2)], True, SHAPE_COLOR, thickness, cv2.LINE_AA)
            # Black text with a thin white halo stays readable on any background.
            text_origin = (int(bx1 * inv), max(12, int(by1 * inv) - 4))
            text_scale = max(0.4, min(height, width) / 900.0)
            text_width = max(1, thickness - 1)
            cv2.putText(output, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, text_scale,
                        (255, 255, 255), text_width + 2, cv2.LINE_AA)
            cv2.putText(output, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, text_scale,
                        (0, 0, 0), text_width, cv2.LINE_AA)
            detections.append(self._make_detection(
                SHAPE_CLASS_ID, label, (bx1 * inv, by1 * inv, bx2 * inv, by2 * inv)))

        draw_results = (cfg or {}).get("draw_results")
        draw = draw_results is None or float(draw_results) >= 0.5
        return (output if draw else self._to_color(frame)), detections

    def run(self):
        input_is_list = isinstance(self.image, list)
        input_images = self.image if input_is_list else [self.image]
        if any(image is None for image in input_images):
            raise ValueError("Input image entries cannot be null.")
        output_images = []
        self.detections = []

        masks = self.mask if isinstance(self.mask, list) else [self.mask]
        for index, input_image in enumerate(input_images):
            img = Image.get_frame(img=input_image, redis_db=self.redis_db)
            self._current_image_uid = self._image_uid(img, input_image)
            source_frame = np.asarray(img.value)
            frame, normalized = self._prepare_frame(source_frame)
            region = None
            mask_input = masks[min(index, len(masks) - 1)] if masks else None
            if any(self._is_detection(item) for item in masks):
                canvas = self._mask_from_detections(masks, source_frame.shape[:2], self._current_image_uid)
                region = self._region_from_mask(canvas, frame.shape[:2])
            elif mask_input is not None:
                mask_image = Image.get_frame(img=mask_input, redis_db=self.redis_db)
                region = self._region_from_mask(np.asarray(mask_image.value), frame.shape[:2])
            output, detections = self.detect(frame, self._user_settings(), region)
            self.detections.extend(detections)
            img.value = self._restore_frame_dtype(output, source_frame, normalized)
            output_images.append(
                Image.set_frame(
                    img=img,
                    package_uID=self.uID,
                    redis_db=self.redis_db,
                )
            )

        self.image = output_images if input_is_list else output_images[0]

        return build_response(context=self)