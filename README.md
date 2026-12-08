# HoughTransform

Hough-based detection for NovaVision. Every detection is checked against the
edge map, so results stay reliable on noisy, broken and partial edges.

## Executors

| Executor | Finds |
| --- | --- |
| Line Detection | Straight lines |
| Circle Detection | Circles |
| Noise-Robust Detection | Lines and circles in noisy images |
| Broken Line Detection | Dashed lines and dashed circle rims |
| Partial Edge Detection | Lines and circle arcs hidden behind other objects |
| Ellipse Detection | Ellipses |
| Shape Detection | Triangle, square, rectangle, quadrilateral (any other four-sided shape), pentagon, hexagon, heptagon, octagon, circle, ellipse |

Each executor opens with its own settings pre-filled (defaults are in
`src/models/PackageModel.py`). Sizes are percentages of the shorter image side.

## Output

An annotated image and a list of detections with `classLabel`
(`line`, `dashed_line`, `crosswalk`, `circle`, `ellipse` or the shape name; shape names are `triangle`, `square`,
`rectangle`, `quadrilateral`, `pentagon`, `hexagon`, `heptagon`, `octagon`, `circle` and `ellipse`).

## Tips for textured images

Bricks, tyres and similar textures produce many short edges, so the defaults
(tuned for clean images) can return too many or too few lines. Raise
Min Line Length until only the lines you want remain. Settings that worked on
the images we tried:

| Image | Executor | Settings |
| --- | --- | --- |
| Brick wall, light mortar | Line Detection | Edge Sensitivity 100, Min Line Length 10, Max Gap 1.5 |
| Brick wall, light mortar (rows only) | Partial Edge Detection | Min Line Length 20 |
| Brick wall or paving, dark mortar | Broken Line Detection | Edge Sensitivity 150, Min Line Length 20 |
| Tyre tread grooves | Line, Partial Edge | Min Line Length 40 |
| Tyre tread grooves | Broken Line Detection | Min Line Length 60 |

## Road lanes

Line, Noise-Robust and Broken Line Detection recognise a road picture (a camera on or
above a road) and report its painted lanes instead of every straight edge. White and
yellow paint is found directly (a thin strip much brighter than the smooth, dark road
on its sides), the dashes of one lane are chained into a single line, and the picture
counts as a road only when at least two lanes meet at a vanishing point ahead and one
of them reaches the bottom of the picture (a single clear edge line that leans like a
lane also counts). Then only lanes are returned, so poles, trees, sky, guardrails and
the painted signs on the road give no lines; any other picture is searched as before.
Every solid lane is drawn on up to the point where the lanes meet (the horizon), because the far
paint is too thin to find but lies on the same straight line; a dashed lane stays where its
dashes are. A lane that bends away (a road curving in the distance) is followed round the bend:
from its far end the paint is read step by step and the lane goes on as further lines, each with
its own angle (a dashed lane goes on from dash to dash). The following stops at a car, a sign or
any wide paint, and at a gap it cannot cross. A drawing with dashed lines
that cross each other (lanes of a road never cross) is not taken for a road.
A line is drawn along its paint strip (a wide line seen in perspective is a wedge, so both of
its edges are fitted, not the blob), the dashed half of a double centre line is found by where the lanes meet,
a solid lane is run on down to the bottom edge of the picture, and the lane search works on a
frame of 640 to 1000 px (a smaller one is enlarged, a larger one reduced), so the lanes do not
depend on the video size.

- Solid lanes are `line`; dashed lanes (Broken Line Detection) are one `dashed_line`
  each. Line and Noise-Robust Detection report solid lanes only.
- **Road Lanes (1/0)** (default 1) switches this off with 0.
- **Extend Lanes to Horizon (1/0)** (default 1): solid lanes run on up to the horizon; with 0 every
  lane ends where its paint was found.
- **Follow Road Bends (1/0)** (default 1): a lane that bends is followed round the bend as extra lines
  with their own angles; with 0 every lane is one straight line.
- **Wide Line Edges (1/0)** (default 1): a wide painted line (a thick yellow centre line) gives its
  two edges as two lines; with 0 it is one line through its middle. Thin lines are one line.
- **Search Region Top (%)** (Line and Broken Line, default 0) leaves the top part of the
  picture out of the search; use it for sky and trees when the picture is not a road
  (or lanes are not found).
- Lanes are found on a 640 x 360 frame in about 30 to 60 ms.
- Not found: a bend that is hidden behind a car or cut by a gap in the paint (the lane stops
  there), paint that is nearly as bright as its surroundings (gravel, snow),
  and lane markings seen from far above or at night.

## Pedestrian crossings

Broken Line Detection also reports each pedestrian crossing as one `crosswalk`
detection (a polygon around it in the image, its box in the output list) instead of a
pile of short lines. Two kinds are recognised:

- zebra stripes: four or more similar bright stripes side by side, at regular
  distances, lying on the road (worn paint is accepted; the first and last stripes may
  be wider or fainter). The count of stripes is written next to the polygon
  (`crosswalk 5`).
- a crossing drawn as two parallel dashed rows (typical in aerial pictures), found when
  the picture is not a road seen from the driver's seat.

Lines and dashed lanes that lie inside a crossing are dropped, so the stripe edges are
not reported as lines. Buildings, grass, bricks and other textures give no crossing
(the stripes must stand out from the rest of the picture, and the road must lie beside
them).

- **Crosswalks (1/0)** (Broken Line, default 1) switches this off with 0.
- Pictures with a shorter side over 480 px are searched at a few fixed sizes, so a
  crossing is found at any resolution; this takes up to about 0.5 s on a large still
  picture. A small frame (video) is searched as it is, in 50 to 120 ms.
- Not found: crossings seen from far away (stripes a few pixels wide), at night, or
  mostly hidden by vehicles; a crossing of two dashed rows needs a picture of about
  450 px or more on the shorter side. A crossing that is only partly recognised gives a
  smaller polygon and a lower stripe count.

## Video and speed

On a road picture (lane search above) Line Detection takes about 40 to 60 ms and Broken
Line Detection about 70 to 100 ms per 640 x 360 frame, 10 to 25 frames per second.
A picture that is not a road goes through the full search, 0.5 to 2 s at that size.

**Frame Reuse (frames)** (Line and Broken Line, default 10) is for a fixed camera: after
a full search, the next frames that show the same scene (nearly every pixel unchanged,
only traffic moving) reuse its lines and crossings, then a full search runs again. The
frame rate then stays above 10 for the usual traffic scene (route and motorway frames
at 640 x 360: 65 to 150 frames per second on average). A scene change or a moving camera
starts a full search at once. 0 searches every frame.

Further ways to speed up: **Search Region Top (%)** leaves the sky out, a lower
**Max Lines** and a higher **Min Line Length** cut the work on busy pictures.

## Small, crowded objects (cells, beads, pills)

Circle Detection and Ellipse Detection normally work on a picture of at most 1280 px
and their smallest size is a percentage, so objects a few pixels wide are lost.
Set **Min Radius (px)** (Circle) or **Min Axis (px)** (Ellipse) to the radius of the
smallest object in original pixels, for example 3 for blood cells about 10 px across.
The original picture is then searched at full resolution (big pictures in tiles) for
regions closed by a dark rim; touching cells are split. Objects larger than the
percentage limit still come from the normal search. The value 0 (default) switches
this off.

- Max Circles / Max Ellipses do not limit this search; up to 5000 objects are returned.
- Objects must be dark-rimmed on a lighter background and most of them must be
  separate enough to show a closed rim, and similar in size. Otherwise nothing is
  returned, so textures and ordinary scenes get no extra circles.
- On the blood smear test picture (1276 x 1280) Circle finds about 3300 cells in
  3 s and Ellipse fits the same cells as ovals. Cells that are blurred or lie at the
  dark edge of the field are the ones missed. Light cells on a dark background are
  not handled.

## Known limitations

- Short joints, such as the vertical joints between bricks, are lost once Min Line
  Length is high enough to remove texture noise. No setting finds both.
- Ellipses with a half-axis below about 5 % of the shorter image side are
  skipped on purpose; lower Min Axis if you need them.
- Images larger than 1280 px are scaled down before detection (except the small-object
  search above, which uses the original resolution).
- Frame Reuse repeats the last search for a fixed camera; a car that stands still for
  longer than the reuse count, or a slowly moving camera, is picked up at the next full
  search (at most 10 frames later by default).

## Layout

```
src/executors/   one small file per executor
src/models/      PackageModel.py
src/utils/       vision_ops.py (algorithms), response.py
```