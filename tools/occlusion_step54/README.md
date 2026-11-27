# DanceMotion Step 54 — geometric first-surface observations

## The next local action

Keep the accepted Step 52/53 outputs. Save `DanceMotion-Step54-Geometric-Occlusion.zip`
in `~/Downloads/`, then run on codiserver:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step54-Geometric-Occlusion.zip"
test ! -L tools
mkdir tools/occlusion_step54
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step54-Geometric-Occlusion.zip" \
  tools/occlusion_step54

log="$(mktemp data/occlusion_step54_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"
bash tools/occlusion_step54/run.sh 2>&1 | tee "$log"
SH
```

No source installer is run. No existing project files are replaced. No package,
model or driver is installed. No physics is stepped, no animation is rebuilt,
no RGB image is rendered, and the native `.blend` is not saved.

The new tool/output paths must be unused. Re-running a completed invocation
stops before overwriting it. Keep partial results and the unique log on failure;
do not remove accepted or partial evidence to bypass an output guard.

## Scope

Use the already accepted `scenes/physics_step52_ten_inspection.blend` and the
three existing capture conditions: `capture_step52_ten_smoke`,
`capture_step53_single_soft`, and `capture_step53_neutral`.

The selected original frames are 401, 751, and 1101. Exact recorded timestamps
are retained. Ten persistent scene IDs, four fixed recording cameras and 32
joints give 3,840 camera-to-joint observations. All 36 original images remain
unchanged and are reused by the new review page. Lighting does not create
additional geometric queries.

This first workflow is deliberately bound to that accepted checkpoint. The
registry/query functions consume a list of 1–10 identities, but this package does
not expose a new arbitrary-scene runner or silently qualify other captures.

## What is measured

The perspective ray starts at the **near clipping plane**, not at an unrelated
constant distance from the camera. Clipping values are camera-axis depths; an
off-axis ray has a correspondingly longer distance to the near plane. Its
half-open endpoint is the original joint center: the start is included, the
joint center itself is excluded. Behind-camera, clipping and image-domain
exclusions are explicit. The privileged inspector is not a recording camera.

The result is one of:

- `same_dancer`: first surface belongs to the target dancer; the exact object and
  primitive are retained. It may be a different body part.
- `other_dancer`: another scene identity owns the first surface.
- `environment`: a registered room mesh is first.
- `no_intersection`: no triangle intersects the declared segment.
- `outside_camera_domain`: no supported query is made; the reason is retained.

**None of these is `visible: true`.** A joint center is not a surface landmark.
First-surface ownership does not establish anatomical visibility, image
observability, segmentation, or learned tracking. Shadows and dark appearance
are not geometric obstructions. A category absent from these samples is counted
as zero, not manufactured.

## One geometry/query path

The existing `src/mesh_rays.py::MeshRayIndex` and
`src/first_surface.py::ray_triangle_distance` perform the intersection queries.
The old orthographic adapter is not relabeled as perspective and is not edited.
The new adapter uses the existing capture calibration and projector.

For each selected sample, Blender copies the evaluated local mesh vertices,
object matrices, polygon lists and its native loop-triangle tessellation for
**every dancer mesh and all six room surfaces**. It does not substitute
analytical capsules or MuJoCo collision soles. The existing actor geometry audit
and fixed-camera checks are reused, without changing their 1 µm and 0.002-pixel
limits.

The complete copied mesh metadata and local vertices rebuild the exact
`lighting_study.nonlighting_snapshot` digest already recorded during RGB
capture. This ties the queried scene to the accepted images and the retained
`.blend` hash. Materials must match the accepted material snapshot and pass the
opaque, two-sided, single-Principled-surface profile. Transparency, refraction,
backface culling, displacement, generated object instances, and unqualified
modifiers cause an explicit stop, not an approximate visibility claim.

Local coordinates and native matrix coefficients are copied without edits.
Their world coordinates are computed with double-precision arithmetic; the
surface is not expanded, padded, displaced or floor-corrected. Exactly equal
hit distances select the lowest global triangle index, with objects sorted by
name and native loop-triangle order retained. This can choose one of coincident
attachment surfaces; it is not an anatomical part-selection rule.

## Native controls, observation and independent-process verification

Before opening the accepted animation, seven known-answer controls are evaluated
in a separate temporary Blender scene. They cover another-owner hit, a same-owner
surface, excluded endpoint, out-of-image query, shape-key deformation revealing
a farther surface, a miss, and near-plane clipping. The temporary scene is
removed. These do not render images or alter the accepted scene.

For the real scene, the tool reuses `capture.audit_sample`, `capture.native_pixels`,
room/camera verification, and the accepted nonlighting/material snapshot helpers.
It saves three full compressed mesh-evidence files and one observation sidecar.
No existing annotations are edited.

A separate standard-Python process reopens that evidence, checks mesh inventory,
polygon tessellation coverage, material declarations, snapshots, original labels,
identities, timestamps and provenance, then recomputes all 3,840 nearest queries.
A plausible intersecting triangle alone cannot pass: a false miss, wrong owner,
farther hit or missing surface is rejected against the full evidence.

This is an **independent process/file recheck using the same intersection
algorithm**, not a second independent ray algorithm. The shared index also has
unchanged inherited tests, and the new suite compares it with exhaustive
triangle enumeration on constructed meshes. Native tessellation and material
observations remain evidence from local Blender execution. Hashes do not prove
honesty of an adversarial native producer. These are floating-point geometric
checks, not exact-arithmetic certificates.

## Progress and outputs

Expected markers:

```text
STEP54_PREREQUISITES_CHECKED images=36 selected_frames=3 source_replacements=0
STEP54_CONTRACT_TESTS_PASS ...
STEP54_NATIVE_CONTROLS
NATIVE_SURFACE_CONTROLS_VERIFIED cases=7
STEP54_LOAD_EXISTING_ANIMATION_NO_RENDER
STEP54_EVALUATE_SAMPLE 1/3 frame=401
STEP54_SURFACE_QUERIES ...
FIRST_SURFACE_OBSERVATIONS_WRITTEN queries=3840 new_RGB_images=0
STEP54_NEAREST_HIT_RECHECK ...
GEOMETRIC_FIRST_SURFACE_VERIFIED
STEP54_RETURN_PACKAGE_CREATED ...
```

New files are confined to:

```text
tools/occlusion_step54/                    # extracted package
data/occlusion_step54/                   # plan, controls, meshes, observations, report
renders/occlusion_step54/                # index.html and review.js
data/occlusion_step54_return.zip         # return evidence, original relative paths
```

The separate uniquely named setup log is also new. Source modules, images,
annotations, reports, animation files and their input hashes are checked again
before successful publication and packaging.

On failure, the log and `data/occlusion_step54/failure.json` are retained when
that directory has been created. `native_failure.json` may give the more direct
native exception. No completed report is manufactured after a failed query.

## Visual review

After `GEOMETRIC_FIRST_SURFACE_VERIFIED` and return-package creation:

```bash
xdg-open ~/Projects/DanceMotion/renders/occlusion_step54/index.html
```

The four panels display the original camera images. Select one of the three
recorded frames and one of the three lighting conditions. Show all dancers or
one ID, toggle the skeleton overlay, and filter the colored points by their
first-surface class. Click or keyboard-focus a point to inspect its original
projection, source recording, ray, owner/object, hit depth, and triangle.

The skeleton lines remain geometric reference lines, not visible limb segments.
The images are not rescaled on disk or modified; the browser scales their display.
The page is a three-timestamp diagnostic, not a new video sequence.

## Return

Return `data/occlusion_step54_return.zip`, the unique setup log, and your
observation of the overlay. The return ZIP contains full evaluated mesh evidence,
all query records, original images/annotations and supporting reports under
project-relative paths. The large native `.blend` stays on codiserver.

If execution stops, send the log and generated failure files, retaining partial
outputs. Do not rerun Steps 52 or 53.

## Validation boundary

The shipped validation JSON and evidence ZIP state exactly which tests ran in
the preparation workspace. Native Blender 5.0.1 is not available there. Passing
constructed tests is not an observed first-surface result on the real scene.
The command above supplies that native acceptance result. No training-data,
physical-interaction, or anatomical-visibility qualification is implied.

## API references used for the native adapter

- Blender 5.0 evaluated dependency graph and temporary evaluated meshes:
  https://docs.blender.org/api/5.0/bpy.types.Depsgraph.html
- Object `to_mesh`, `to_mesh_clear`, `evaluated_get`, and shape keys:
  https://docs.blender.org/api/5.0/bpy.types.Object.html
- Mesh loop triangles:
  https://docs.blender.org/api/5.0/bpy.types.Mesh.html
- Material backface-culling semantics:
  https://docs.blender.org/api/5.0/bpy.types.Material.html
