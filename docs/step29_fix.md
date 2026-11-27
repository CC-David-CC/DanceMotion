# Step 29 repair — consistent triangle-edge intersections

## What failed

The Step 29 updater and source-motion checks passed on codiserver. Blender
5.0.1 passed the small native-BVH contract fixture, rendered `front_0001.png`,
then failed while checking a returned triangle witness. No successful smoke
observation/report was committed. Preserve the failed directory and log.

The original code was reproduced unchanged using an isolated official Blender
5.0.1 Linux build. Its archive matched Blender's published SHA-256; no package
installation or change to David's workstation was involved in this reproduction.
The same witness exception occurred after the first front image.

The captured failing target was `dancer_003.left_shoulder`, at world position
`(-1.78, 1.1, 1.46)` metres. The relevant distances along its camera ray were:

| Quantity | Distance |
| --- | ---: |
| Declared segment endpoint | 5.9697750248682135 m |
| Native BVH's returned internal cylinder cap | 5.969772815704346 m |
| Double-precision intersection with that cap | 5.969777983561081 m |
| Actual enclosing shoulder-sphere intersection | 5.925639654713764 m |

The returned cap's true intersection was about 2.96 micrometres beyond the
endpoint. More importantly, the evaluated mesh contained a shoulder surface
44.13537 millimetres before the joint center. The native hit query missed that
earlier surface, even when tested on the sphere alone. Its near-shared-edge
float32 intersection behavior caused a genuine nearest-surface error.

Increasing the witness tolerance or accepting the cap would therefore have
concealed the error. Changing camera rounding or displacing the ray could move
this one failure without establishing a correct general rule.

## The repaired model

The rendered world triangles remain the geometry authority. Their vertices
are copied from evaluated Blender meshes as before. The camera, scene motion,
root positions, materials, renderer geometry audits and six ownership controls
are preserved.

The query now uses one double-precision path:

1. Group the evaluated triangles by their existing render object.
2. Intersect conservative world-space object bounds with the declared ray.
3. Search candidate objects in ray-entry order and test their triangles with
   the canonical shared-edge intersection predicate.
4. Return the nearest intersection strictly before the joint center, retaining
   the original triangle index and ownership witness.

There is no native-query fallback. Object bounds only accelerate the search;
they do not define a second body shape. Outward floating-point rounding keeps
possible boundary candidates in the search, without enlarging the triangles.
The index copies its input geometry and has an explicit deterministic rule for
exact distance ties.

The former CPU plane-then-edge predicate also had a shared-edge crack. A
rotated, float32-quantized cube provided a counterexample: a ray through a face
diagonal missed both adjacent front triangles. The replacement projects all
triangle vertices into the same ray-aligned coordinate system. Adjacent
triangles then evaluate a common edge with matching arithmetic and opposite
signs. This is the shared-edge/watertight formulation, implemented in Python
double precision. It remains floating-point geometry, not an exact-arithmetic
certificate.

The segment remains origin-inclusive and endpoint-exclusive. The existing
near-parallel threshold is retained and declared. The 10-micrometre witness
tolerance is unchanged and applies only to recorded point/distance agreement;
it does not pad edges or extend the segment.

Both the renderer's query and witness validation deliberately use the same
canonical triangle predicate. The verifier recomputes the ray and checks the
recorded witness, ownership, source geometry, images and fixture controls; it
is not a second algorithmically independent triangle implementation and does
not prove the absence of an unreported earlier triangle. Independent analytic
and Moller-Trumbore references are used in the tests.

Ray metadata is now `dancemotion.first_surface.v2`, recording the numerical
method and witness limitations. The six classifications and hit-record fields
are unchanged. The enclosing observation format remains
`dancemotion.observation.v2`.

## Executed development validation

The captured native failure is now a regression. The repaired index chooses
the enclosing sphere before the internal cap; the cap alone is correctly
rejected because its intersection lies beyond the endpoint.

The pure checks include 12 first-surface test methods and 10 mesh-index test
methods. They cover the captured failure, the quantized cube crack, shared
edges and vertices, winding, degenerate/coplanar triangles, half-open endpoints,
candidate-bound ordering, caller mutation and malformed data. Independent
reference comparisons and varied scales/rotations are included. A separate
10,000-case rotated quantized-cube shared-edge sweep produced no misses.

Both the repaired three-frame smoke sample and the complete sequence were
actually rendered in the isolated Blender 5.0.1 runtime and verified:

| Check | Smoke sample | Complete sequence |
| --- | ---: | ---: |
| Rendered source frames | 1, 37, 73 | All 96 |
| Images | 18 | 576 |
| Projection/ray records | 1,728 | 55,296 |
| Passing fixture ownership controls | 18 | 576 |
| Maximum projection discrepancy | 0.0009724010264 px | 0.0009814560229 px |
| Minimum diagonal projected-body gap | 23.77713395 px | 19.61397582 px |
| Completion marker | `OCCLUSION_SMOKE_VERIFIED` | `OCCLUSION_SEQUENCE_VERIFIED` |

The smoke check validated 910 hit witnesses. Across the complete sequence,
the rear actor's front-view rays included 1,673 blocked by another actor and
1,399 target-owned. All 9,216 diagonal-view rays had the target actor's surface
first. The complete render recorded 280.54 seconds in this development runtime;
that is not a prediction for codiserver. The original 0.001-pixel projection
threshold and one-micrometre rendered-geometry audit threshold both passed.

The actual smoke overlay was rasterized and visually inspected: the front-view
overlap and clear diagonal view match their ownership annotations. These are
development-workspace measurements. The commands below establish the result
on codiserver.

## Installation scope

Save `dancemotion_step29_fix.py` to `~/Downloads/`. It checks the exact installed
Step 29 sources, stages seven preflight scripts, backs up replacements, and
installs the repair. Checkpoints are written beneath
`data/source_backups/step29-fix-<UTC timestamp>/`.

Replaced files:

```text
src/render_scene.py
src/first_surface.py
src/verify_occlusion_sequence.py
tests/test_first_surface.py
docs/step29.md
```

Added files:

```text
src/mesh_rays.py
tests/test_mesh_rays.py
docs/step29_fix.md
```

The updater does not alter generated data or renders, install dependencies,
download Blender, or perform privileged actions. Existing source changes or a
partial conflicting installation are reported for inspection. `--apply`
includes staged checks; `--check` performs those checks without installation.
Avoid editing the project concurrently with installation.

## Resume from the existing generated source

The original `make_occlusion_sequence.py` command already succeeded. Reuse
`data/occlusion_sequence.json`; do not rerun the generator or original Step 29
installer. Use a fresh render name so the failed run remains available.

```bash
bash -e <<'SH'
cd ~/Projects/DanceMotion

python3 ~/Downloads/dancemotion_step29_fix.py --apply

if ! blender -b -t 2 --python-exit-code 1 \
  --python src/render_scene.py -- data/occlusion_sequence.json \
  --frames 1,37,73 --output-name occlusion_smoke_fixed \
  > data/occlusion_smoke_fixed.log 2>&1
then
  cat data/occlusion_smoke_fixed.log
  exit 1
fi

python3 src/verify_occlusion_sequence.py \
  data/occlusion_smoke_fixed_observations.json
SH
```

Expected final marker: `OCCLUSION_SMOKE_VERIFIED`.

```bash
xdg-open ~/Projects/DanceMotion/data/occlusion_smoke_fixed_overlay.svg
```

Return the terminal output, `data/occlusion_smoke_fixed_report.json`, and
`data/occlusion_smoke_fixed_overlay.svg`. If the render fails, return
`data/occlusion_smoke_fixed.log`.

Surface ownership remains a geometric simulator diagnostic. Internal-joint
visibility, inferred identities, learned RGB tracking, physical dynamics and
human-data transfer are outside this repair.
