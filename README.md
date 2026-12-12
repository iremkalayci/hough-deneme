# HoughTransform

## Overview

HoughTransform finds straight lines, circles, ellipses and simple polygons in an image
with the Hough transform. Every candidate that the voting step proposes is then checked
against the edge map, so results stay reliable on noisy, broken and partial edges. The
package needs no model and no training data.

The package has seven executors. Each one runs the part of the pipeline that fits its job
and shows only the settings that matter for it.

| Executor | Finds |
| --- | --- |
| Line Detection | Straight lines |
| Circle Detection | Circles and rings that share a centre |
| Noise-Robust Detection | Lines and circles in noisy images |
| Broken Line Detection | Dashed lines, dashed circle rims and pedestrian crossings |
| Partial Edge Detection | Lines and circle arcs hidden behind other objects |
| Ellipse Detection | Ellipses |
| Shape Detection | Triangle, square, rectangle, quadrilateral (any other four-sided shape), pentagon, hexagon, heptagon, octagon, circle, ellipse |

How a picture is processed:

1. The picture is converted to gray scale and, when its longer side is above 1280 px,
   scaled down. Results are mapped back to the original size.
2. An edge map is built: noise is estimated and removed, local contrast is equalised
   (CLAHE) and the Canny thresholds are taken from the picture itself.
3. Candidates are proposed by voting: a standard Hough accumulator for lines, Hough
   circle voting for circles. Ellipses are fitted to edge chains.
4. Each candidate is verified on the edge pixels (distance, gradient direction, support
   along the outline), pieces of one line are merged, and detections that explain each
   other (a chord of a circle, a circle that only follows a straight line) are removed.

## Inputs

| Input | Description |
| --- | --- |
| Image (`inputImage`) | One image or a list of images. Gray, BGR or BGRA. Pictures of type uint8 are used as they are; float pictures with values in [0, 1] or [0, 255] and integer pictures in [0, 255] are converted to uint8 first. |

## Configuration Parameters

Lengths, gaps, radii and areas are percentages of the image size, so one value behaves
alike at different resolutions. Each executor opens with its own settings filled in.

### Number settings

| Setting | Executor | Default | Range | Description |
| --- | --- | --- | --- | --- |
| Edge Sensitivity (%) | All | 100 | 10-500 | Scales the automatic edge threshold. Above 100 keeps fainter edges, below 100 only strong ones. |
| Denoise Strength (%) | Noise-Robust | 100 | 0-300 | Scales the automatic noise removal; 0 switches strong denoising off. |
| Min Line Length (%) | Line, Noise-Robust | 8 | 1-100 | Shortest accepted line. |
| Min Line Length (%) | Broken Line, Partial Edge | 10 | 1-100 | Same setting with a longer default. |
| Max Gap (%) | Line | 1.5 | 0.1-100 | Largest gap bridged inside one line. |
| Max Gap (%) | Broken Line | 30 | 0.1-100 | Same setting with a wide default for dashed lines. |
| Min Dash Fill (%) | Broken Line | 22 | 5-100 | Share of a dashed line that must be visible. |
| Max Lines | Line | 200 | 1-1000 | Most lines returned. |
| Min Radius (%) | Circle | 1.5 | 0.5-100 | Smallest circle radius. |
| Min Radius (px) | Circle | 0 | 0-200 | Smallest radius in original pixels. 0 = off. See "Small, crowded objects". |
| Max Radius (%) | Circle | 50 | 1-200 | Largest circle radius. |
| Min Edge Support (%) | Circle | 66 | 5-100 | Share of the outline that must lie on edges. |
| Min Edge Support (%) | Noise-Robust, Ellipse | 60 | 5-100 | Same setting. |
| Min Edge Support (%) | Broken Line | 40 | 5-100 | Same setting, lower for broken rims. |
| Min Edge Support (%) | Partial Edge | 35 | 5-100 | Same setting, lower for partial arcs. |
| Min Arc Coverage (%) | Partial Edge | 25 | 5-100 | Share of a full circle an arc must cover. |
| Max Circles | Circle | 60 | 1-500 | Most circles returned. |
| Min Axis (%) | Ellipse | 5 | 0.5-50 | Smallest ellipse axis. |
| Min Axis (px) | Ellipse | 0 | 0-200 | Smallest axis in original pixels. 0 = off. |
| Max Ellipses | Ellipse | 40 | 1-500 | Most ellipses returned. |
| Min Shape Area (%) | Shape | 0.1 | 0.001-50 | Smallest shape area. |
| Corner Tolerance (%) | Shape | 2 | 0.5-10 | How far an outline may stray from a polygon; higher gives shapes with fewer corners. |
| Max Shapes | Shape | 60 | 1-500 | Most shapes returned. |
| Search Region Top (%) | Line, Broken Line | 0 | 0-95 | Leaves this much of the picture top out of the search (sky, trees). |
| Frame Reuse (frames) | Line, Broken Line | 10 | 0-100 | For video: frames that reuse the last full search. 0 = search every frame. |

### On / Off settings

On/off settings are check boxes. Checked is On, unchecked is Off. A flow saved with the
earlier 1/0 numbers still loads: 1 is On, 0 is Off.

| Setting | Executor | Default | Effect |
| --- | --- | --- | --- |
| Road Lanes | Line, Noise-Robust, Broken Line | On | On a road picture, report the painted lanes instead of every straight edge. Off: normal search. |
| Extend Lanes to Horizon | Line, Noise-Robust, Broken Line | On | Solid lanes run on to the point where the lanes meet. Off: a lane ends where its paint was found. |
| Follow Road Bends | Line, Noise-Robust, Broken Line | On | A lane that bends away is followed round the bend as extra lines. Off: every lane is one straight line. |
| Wide Line Edges | Line, Noise-Robust, Broken Line | On | A wide painted line gives its two edges as two lines. Off: one line through its middle. Thin lines are always one line. |
| Crosswalks | Broken Line | On | Report each pedestrian crossing as one detection. Off: none. |
| Round Parts | Shape | Off | Also report round parts (cans, nuts, mounting holes) that have no closed edge outline. |
| Rect Parts | Shape | Off | Also report rectangular parts (ICs, connectors, capacitor boxes) that have no closed edge outline. |

## Outputs

| Output | Description |
| --- | --- |
| Detections (`outputDetections`) | One entry per detection: bounding box (left, top, width, height), `classId`, `classLabel`, the image UID and the found geometry (below). `confidence` is empty, because a Hough vote count is not a calibrated confidence. |

The package returns no image. To see the results, connect a Draw Bounding Box or Draw Label
node to the detections and the same picture.

| classId | classLabel | Reported by |
| --- | --- | --- |
| 0 | `line` | Line, Noise-Robust, Broken Line, Partial Edge |
| 1 | `circle` | Circle, Noise-Robust, Broken Line, Partial Edge |
| 2 | `ellipse` | Ellipse |
| 3 | the shape name (`triangle`, `square`, `rectangle`, `quadrilateral`, `pentagon`, `hexagon`, `heptagon`, `octagon`, `circle`, `ellipse`) | Shape |
| 4 | `dashed_line` | Broken Line |
| 5 | `crosswalk` | Broken Line |

The bounding box is always the box around the found object. Next to it, each entry carries the
object itself, in pixels of the input picture (the other geometry fields are empty):

| Reported as | Geometry field | Content |
| --- | --- | --- |
| `line`, `dashed_line` | `keyPoints` | Two points: the start and the end of the line. |
| `crosswalk` and the shapes | `keyPoints` | The corners of the outline, in order (a round shape is a closed polyline of about 70 points). |
| `circle` | `circle` | `cx`, `cy` and `radius`. |
| `ellipse` | `ellipse` | `cx`, `cy`, `width` and `height` (full axis lengths) and `angle` in degrees. |

A draw node that only reads the bounding box draws a slanted line as the rectangle around it;
use the key points of the entry to draw the line itself. Points can lie a little outside the
picture when an object runs over the border, and the outline of a round shape can be wider than
its box.

## Use Case Examples

### Textured images

Bricks, tyres and similar textures produce many short edges, so the defaults (tuned for
clean images) can return too many or too few lines. Raise Min Line Length until only the
lines you want remain. Settings that worked on the pictures we tried:

| Image | Executor | Settings |
| --- | --- | --- |
| Brick wall, light mortar | Line Detection | Edge Sensitivity 100, Min Line Length 10, Max Gap 1.5 |
| Brick wall, light mortar (rows only) | Partial Edge Detection | Min Line Length 20 |
| Brick wall or paving, dark mortar | Broken Line Detection | Edge Sensitivity 150, Min Line Length 20 |
| Tyre tread grooves | Line, Partial Edge | Min Line Length 40 |
| Tyre tread grooves | Broken Line Detection | Min Line Length 60 |

### Road lanes

Line, Noise-Robust and Broken Line Detection recognise a road picture (a camera on or
above a road) and report its painted lanes. White and yellow paint is found directly: a
thin strip much brighter than the smooth, dark road beside it. The dashes of one lane are
chained into a single lane. A picture counts as a road only when at least two lanes meet at
a vanishing point ahead and one of them reaches the bottom of the picture. Then only lanes
are returned, so poles, trees, sky and guardrails give no lines. Any other picture is
searched as usual.

- Solid lanes are `line`; dashed lanes (Broken Line Detection only) are one `dashed_line`
  each.
- Solid lanes run on up to the horizon; Follow Road Bends continues a bending lane
  round the bend; Wide Line Edges gives both edges of a thick centre line.
- Search Region Top (%) leaves the top of the picture out when the picture is not a road
  or the lanes are not found.
- The lane search works on a frame of 640 to 1000 px (a smaller picture is enlarged, a
  larger one reduced), so lanes do not depend on the video size.

### Pedestrian crossings

Broken Line Detection reports each crossing as one `crosswalk` detection instead of a pile
of short lines. Two kinds are recognised: zebra stripes (four or more similar bright
stripes side by side at regular distances, lying on the road) and a crossing drawn as two
parallel dashed rows (typical in aerial pictures). Lines that lie inside a crossing are dropped. In a
picture with a crossing that is not a road seen from the driver's seat (a street, a view
from above) only the crossing is reported; switch Road Lanes off to get all lines again.

### Video

Line and Broken Line Detection can reuse a search. With a fixed camera, the frames that
show the same scene (nearly every pixel unchanged, only traffic moving) reuse the lines
and crossings of the last full search, then a full search runs again. Frame Reuse sets how
many frames are reused; the cache belongs to the node. A scene change or a moving camera
starts a full search at once. Search Region Top (%), a lower Max Lines and a higher Min
Line Length also cut the work on busy pictures.

### Objects made of rings (bearings, washers, hubs)

Circle Detection reports one circle per place, so the grooves and the bore of a ring-shaped
part would be dropped as copies of its biggest ring. When two circles with the same centre
are found, Circle Detection also searches that centre for the other rings (every radius,
the centre allowed to drift a little) and keeps the ones with a clean closed rim. Min Edge
Support sets how clean a ring must be.

### Small, crowded objects (cells, beads, pills)

Circle and Ellipse Detection normally work on a picture of at most 1280 px and their
smallest size is a percentage, so objects a few pixels wide are lost. Set Min Radius (px)
or Min Axis (px) to the radius of the smallest object in original pixels, for example 3
for blood cells about 10 px across. The original picture is then searched at full
resolution (big pictures in tiles) for regions closed by a dark rim; touching cells are
split. Objects above the percentage limit still come from the normal search. Max Circles
and Max Ellipses do not limit this search. It needs dark-rimmed objects on a lighter
background that are mostly separate and similar in size; otherwise nothing extra is
returned.

### Circuit boards and similar parts

On a photographed board the rim of a capacitor can or a nut is broken by glare, print and
leads, and the outline of an IC or a connector is broken by pins and shadows.

- Round Parts proposes circles by gradient voting and keeps one when the colour just
  inside the rim differs from the colour just outside on almost every sector.
- Rect Parts builds boxes from merged straight edges whose four sides each show a colour
  change, and from bright, colourless patches that fill a rotated rectangle. Boxes that
  overlap or sit inside a shape already found are dropped.
- Both only add shapes; they never remove one the normal search found. Max Shapes limits
  what each of the two passes adds.
- Keep them Off on other pictures: Rect Parts also reports windows, bricks and lane dashes,
  and Round Parts adds circles where there are none.

### Checking the results

Connect a Draw Bounding Box or Draw Label node after the package, with the same picture
and the detections. These nodes draw boxes (see Outputs), so judge a slanted line by the
size and position of its box; its two end points are in `keyPoints` of the entry.

## Limitations and Notes

Limits that come from the method:

- Only shapes with a formula are found: lines, circles and ellipses. Curved lanes and free
  forms are not found as one piece. Closed shapes are classified from their outline, which
  is not Hough voting.
- Everything depends on the edge map. Low contrast, blur and shadow remove votes; texture
  (bricks, leaves, tyres) adds chance alignments. The thresholds are calculated from the
  picture and a density guard raises them on dense textures, but no single setting fits
  every picture.
- A Hough line is infinite. The end points are found afterwards from the edge pixels.
  Small, distant dashes of a dashed line can be missed, so the number of dashes can differ
  between pictures.
- Circles and ellipses need a radius range. Ellipses have five parameters, which makes
  them slower and more sensitive than circles.
- The package finds geometry only. It does not know whether a line is a lane, a fence or
  a cable.

Notes on the package:

- Short joints, such as the vertical joints between bricks, are lost once Min Line Length
  is high enough to remove texture noise. No setting finds both.
- Ellipses with a half-axis below about 5 % of the shorter image side are skipped on
  purpose; lower Min Axis if you need them.
- Pictures larger than 1280 px are scaled down before detection (except the small-object
  search, which uses the original resolution).
- Noise adds false lines from a certain level on. Noise-Robust Detection is the executor
  meant for such pictures.
- On a very dense texture the edge threshold is raised again whenever more than about 6 %
  of the pixels would be edges, so Edge Sensitivity above 100 changes almost nothing
  there; below 100 it works as usual.
- A lane of which only a short stretch is visible (a car hides the rest) is run on to the
  horizon from that stretch, so its far end can be off by a few pixels.
- Lanes are not found where a bend is hidden behind a car or cut by a gap in the paint,
  where the paint is nearly as bright as its surroundings (gravel, snow), or on pictures
  of lane markings seen from far above or at night. Crossings are not found when seen
  from far away (stripes a few pixels wide), at night or mostly hidden by vehicles.
- Frame Reuse repeats the last search for a fixed camera; a car that stands still for
  longer than the reuse count, or a slowly moving camera, is picked up at the next full
  search.
- Round Parts, Rect Parts and Road Lanes are not Hough detectors. They look at colour and
  paint brightness, so they react more to light, shadow and camera angle than the rest.
- A new node may show the check boxes empty. Tick the ones you need (for example Road
  Lanes on a road picture).

## Development

```
src/executors/   one small file per executor; HoughTransform.py holds the shared logic
src/models/      PackageModel.py: inputs, outputs and the settings of every executor
src/utils/       image processing that does not depend on the SDK, by topic
```

The files in `src/utils/`:

| Group | Module | Content |
| --- | --- | --- |
| Hough core | `common` | Shared circle and curve geometry, settings lookup |
| | `edges` | Edge map: denoising, local contrast, self-calibrated Canny |
| | `segments` | Merging and filtering of line segments |
| | `lines` | Straight lines: standard Hough accumulator, then verification |
| | `dashed` | Dashed lines and dashed circles |
| | `circles` | Circles and concentric rings |
| | `ellipses` | Ellipses |
| | `shapes` | Closed contours and their classification |
| | `overlaps` | Which detection explains which |
| Extensions | `lanes` | Road lane markings (paint, not edges) |
| | `crosswalks` | Pedestrian crossings |
| | `small_round` | Cells, beads, pills |
| | `board_parts` | Round and rectangular parts of a photographed board |
| Glue | `vision_ops` | Thin facade that exposes the functions the executor uses |
| | `response` | Builds the NovaVision response from the detections |

The core modules never import the extensions; the extensions only use the core. Each
extension has its own setting (Road Lanes, Crosswalks, Round Parts, Rect Parts and the
pixel limits for small objects). With Road Lanes and Crosswalks off, the line executors
run the Hough pipeline alone.

To add a detector:

1. Put the logic in a module under `src/utils/` and export it from `vision_ops.py`.
2. Call it from `analyze` in `src/executors/HoughTransform.py`.
3. Add its settings to `PackageModel.py` with a unique `name`, a default and a title, and
   list them in the executor's `Configs` class.
4. On/off settings are check boxes saved as `["on"]` or `[]`; `_user_settings` turns them
   into 1.0 or 0.0 for the detectors.

`setup.py` already lists `src.utils` in `packages`, so new modules are packaged without
changes. Commit messages follow Conventional Commits (`feat:`, `fix:`, `perf:`).