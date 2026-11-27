# DanceMotion Step 29 — controlled overlap and first-surface evidence

The original native-BVH sampler failed the first local smoke run at a shared
triangle edge. Install the repair described in `docs/step29_fix.md` before
continuing this step. The scene, camera and ownership-control requirements
below are preserved; the query now uses one double-precision triangle path
over the evaluated mesh snapshot.

## Earned checkpoint: Step 28

David returned the actual four-case `lifting_step28/report.json` and its
`overlay.svg`. All four cases account for 96 frames, 24 fps, three persistent
people and 9,216 joint positions. The original frame numbers and timestamps
are complete. The solver hash matches the delivered source. The overlay hash
and both embedded source-image hashes match the report.

| Experiment | Measured result |
| --- | --- |
| Clean paired views | 9,216 estimates; 3D RMS 0.195411 micrometres; maximum 0.630168 micrometres |
| Independent Gaussian noise, sigma 1 pixel per coordinate | 9,216 estimates; mean 11.4176 mm, RMS 13.0585 mm, p95 23.5436 mm, maximum 47.0261 mm |
| Front view only | Rank 2; all 9,216 positions unobservable; no unique 3D coordinates |
| Exact duplicate of front view | Rank 2; all 9,216 positions unobservable; no unique 3D coordinates |

Paired camera conditioning is 3.009825. The singular values predict a 3D RMS
error of `sqrt(sum(1/s_i**2)) = 0.01306555 m` for independent unit-variance
pixel-coordinate noise in this unconstrained linear estimator. The measured
13.0585 mm agrees with that prediction. This is a sensitivity result for these
cameras and this noise experiment, not a universal one-pixel accuracy claim.

These results establish a calibrated oracle geometry baseline. Joint centers,
correspondences and calibration were supplied. No RGB detector, inferred
identity, temporal filter or articulated-body fit was evaluated.

Returned report SHA-256:
`3314c2c6b021510600e7615a95abc99cf6e56b22ab9267d904e4e66e3914d50a`

Returned overlay SHA-256:
`ae3c544b7b92cdb48229a857a0786211f90c2ea4eb6a368a22abd570b70c61dc`

## The next bounded result

Use the same anchored relevé motion with fixed actor translations. Two actors
overlap in the ordinary front view; the ordinary diagonal view separates all
three conservative projected body bounds. No actor walks or slides across the
floor. Their material anchors remain fixed, and separating axes between their
conservative surface boxes prove inter-person separation for this fixture.

| Actor | Base world X | Base world Y | Role in this fixture |
| --- | ---: | ---: | --- |
| dancer_001 | 0.40 m | 1.10 m | Foreground actor |
| dancer_002 | 0.40 m | -1.10 m | Rear actor |
| dancer_003 | -1.55 m | 1.10 m | Separate reference actor |

The existing phase offsets, root correction, shoe model and joint rotations
remain intact. The generator transforms the canonical root positions by a
constant translation. Its analyzer transforms them back only to reuse the
existing motion validator, then checks the translated world geometry.

The analytic precheck finds at least 0.35 m of separating-axis clearance
between every pair of enclosing actor boxes, and about 19.61 pixels of
horizontal separation between diagonal projected body bounds. Those are
pre-render predictions. Returned camera matrices and geometry must still pass
the local rendering check.

## Define the measurement before using it as a label

Projected anatomical joint centers are often inside opaque body geometry.
Calling every projected point "visible" would create a misleading dataset.

For each projected center, Step 29 queries the segment from the orthographic
camera plane toward that center. It records the first opaque rendered surface
strictly before the center, using evaluated mesh triangles from the current
frame. This query has six possible classifications:

| Classification | Meaning |
| --- | --- |
| `target_owner` | The first surface belongs to the target actor |
| `other_actor` | Another actor owns the first surface |
| `environment` | The floor owns the first surface |
| `no_hit` | The segment returned no surface hit |
| `out_of_frame` | The center projects outside the image rectangle |
| `behind_camera` | The center lies on or behind the camera plane |

`target_owner` does not establish that a particular anatomical joint is
visible. A different body part of the same actor can cover that ray. The
query also does not apply camera clipping planes or raster antialiasing. It
is a geometric obstruction diagnostic, with explicitly supplied identities
and internal centers, kept on the simulator/evaluator side.

The renderer indexes evaluated current actor meshes and the floor by their
world-space object bounds. Absent actors are excluded explicitly. An object-to-owner registry
and each hit's triangle, point and distance accompany the result. The CPU
verifier checks the segment/triangle intersection, owner consistency, and that
the witness vertices belong to the named canonical primitive or shoe face.
The candidate triangle intersections use a double-precision shared-edge
predicate. Nearestness and no-hit remain recorded renderer measurements;
a witness alone cannot prove the absence of an earlier triangle.

The 10-micrometre witness tolerance bounds agreement of the recorded position
and distance. It does not enlarge triangles or extend the ray segment. The
existing one-micrometre rendered-geometry audit remains separate.

Six pelvis-ray controls are checked for every rendered frame. The rear pelvis
must be blocked by the foreground actor in the front view and have its own
actor first in the diagonal view. The foreground and reference pelvis rays
must have their own actor first in both views. These expectations are fixture
acceptance conditions; the renderer computes the hits from geometry.

Blender API references used for evaluated mesh extraction:

- [Evaluated dependency-graph geometry](https://docs.blender.org/api/current/bpy.types.Depsgraph.html)
- [Mesh loop triangles](https://docs.blender.org/api/current/bpy.types.Mesh.html)

The original sampler used [BVHTree ray casting](https://docs.blender.org/api/current/mathutils.bvhtree.html).
The repaired sampler described in `docs/step29_fix.md` queries the evaluated
triangles through the canonical double-precision predicate instead.

## Architecture and installation

The update replaces `src/render_scene.py` and `src/verify_releve_sequence.py`,
with both previous files backed up under `data/source_backups/step29-<UTC>/`.
Eight files are added:

```text
src/first_surface.py
src/make_occlusion_sequence.py
src/verify_scene_observations.py
src/verify_occlusion_sequence.py
tests/test_first_surface.py
tests/test_occlusion_sequence.py
tests/test_occlusion_observations.py
docs/step29.md
```

Common source/FK/surface/image/projection checks now live in one shared scene
verifier. The relevé verifier still imposes its original motion conditions and
returns its existing report interface. The overlap verifier adds the new
fixture and first-surface conditions. Existing Step 27/28 source data, images,
videos, reports and solver are preserved.

The renderer gains first-surface annotations for its existing path. There is
no overlap-specific render mode, separate rig, altered camera fit, privileged
crop passed to an observer, or new dependency installation. Diagnostic shoe
views still fit their target; they are not required to hide neighboring actors.

The updater checks the expected installed sources, stages all six specified
preflight scripts, and installs only after those checks succeed. Do not edit
project sources concurrently. Use `--check` for a source-preserving staged
check; `--apply` already includes that check. Exact complete installations are
recognized. A partial or conflicting installation is reported for inspection.

## Original Step 29 installation and smoke command

These were the initial Step 29 commands. After the reported failure, use the
repair commands in `docs/step29_fix.md`, which reuse the existing source and
preserve the failed render directory.

For the original installation record, the updater was saved as
`~/Downloads/dancemotion_step29.py` and run as follows:

```bash
bash -e <<'SH'
cd ~/Projects/DanceMotion

python3 ~/Downloads/dancemotion_step29.py --apply
python3 src/make_occlusion_sequence.py

if ! blender -b -t 2 --python-exit-code 1 \
  --python src/render_scene.py -- data/occlusion_sequence.json \
  --frames 1,37,73 --output-name occlusion_smoke \
  > data/occlusion_smoke.log 2>&1
then
  cat data/occlusion_smoke.log
  exit 1
fi

python3 src/verify_occlusion_sequence.py \
  data/occlusion_smoke_observations.json
SH
```

The generator requires fresh `data/occlusion_sequence.json` and
`data/occlusion_sequence_math_report.json` destinations. If they already exist
from a successful generation, reuse them and start with the Blender command.
An occupied render directory is refused; use a new `--output-name` to preserve
an earlier run. The verifier can regenerate its derived report and overlay.

Expected smoke completion marker:

```text
OCCLUSION_SMOKE_VERIFIED
```

This covers three original source times, 18 images, 1,728 projections and
first-surface records, plus 18 fixture ray controls. The complete source
mathematics covers all 96 frames. A smoke sample cannot earn full rendered
sequence status.

Open:

```bash
xdg-open ~/Projects/DanceMotion/data/occlusion_smoke_overlay.svg
```

Return the terminal output, `data/occlusion_smoke_report.json`, and
`data/occlusion_smoke_overlay.svg`. The overlay shows ordinary front/diagonal
images with supplied joint centers colored by the first surface's owner.

Only after the smoke evidence is accepted, a full render can use the same
source with the `--frames` option omitted and a fresh output name. The
verifier recognizes complete coverage as `OCCLUSION_SEQUENCE_VERIFIED`.
The existing `encode_releve_sequence.py` remains specific to the original
relevé fixture and is not the encoder entry point for this new fixture.

## Validation boundary

The preflight scripts exercise the old relevé observation contract, the Step
28 solver and evaluator, new ray mathematics and witness rejection, translated
motion and separation, and the new overlap-observation contract. Hand-built
PNG/triangle fixtures are explicitly test data, not Blender evidence. The
repair adds regression checks for the captured native shared-edge miss,
double-precision edge consistency, object-bound culling, nearest-hit selection,
winding, misses and segment endpoints.

The original Step 29 development used mathematical and contract fixtures.
After the local failure, the repair was reproduced and exercised with an
isolated official Blender 5.0.1 build. See `docs/step29_fix.md` for the measured
repair validation and the correct resume commands. Physical dynamics, anatomical visibility, learned
RGB detection, inferred identity, and human-data transfer remain subsequent
work; these measurements do not claim those capabilities.
