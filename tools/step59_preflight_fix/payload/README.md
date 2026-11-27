# DanceMotion Step 59 — complete targets and per-view obstruction evidence

## Run
Save `DanceMotion-Step59-Oracle-Obstruction.zip` in `~/Downloads/`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step59-Oracle-Obstruction.zip"
test ! -L tools
mkdir tools/occlusion_step59
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step59-Oracle-Obstruction.zip" \
  tools/occlusion_step59
log="$(mktemp data/occlusion_step59_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"
bash tools/occlusion_step59/run.sh 2>&1 | tee "$log"
SH
```

Use the installed Python and Blender **5.0.1**. No dependencies are installed.
No existing source files are replaced. No RGB image is rendered, altered, copied
into a new training input, or filled in. No physics or animation bake runs; the
accepted `.blend` is never saved. New output names must be unused. Preserve partial
outputs on a stop, rather than deleting them to bypass an occupied-output guard.

## What "perfect view" means here

Every camera observation is paired, on the **supervisor side**, with the original
complete simulator pose. Hidden joints remain valid training targets. This is
truth read from the simulator, **not a model hallucination or a detector result**.
The image-only reader remains unchanged and returns only the original PNG bytes,
image size, permitted timestamp, and opaque routing identifiers.

At training time the intended pairing is:

```
input: ordinary camera RGB and permitted metadata
supervision: complete pose + camera-specific geometric evidence map
```

At deployment a future model may infer hidden joints from its learned prior and
observed history. It does not receive the true hidden coordinates from a live
simulator. Its inferred completion must stay identified as inference, with its
own calibrated uncertainty; this step does not train that model or manufacture
confidence values. Full oracle truth is not proof the view uniquely determines it.

An explicit oracle baseline may use privileged geometry, but must remain labeled
oracle. Do not feed the review HTML, calibration targets, IDs, complete poses, or
exposure masks to an image-only model as though they came from the camera.

## Scope and preserved inputs

The accepted two-dancer sequence has **25 times**, source frames **701,705,…,797**,
four fixed recording cameras and one moving camera. This step reuses all **125 RGB
images** and their exact per-time calibrations. It retains all observation IDs,
stream IDs, source timestamps, episode/world IDs, and source performance lineage.
There are **8,000 original camera-to-joint queries**, and **1,600 unique timestamped
3D joint targets**. Every selected camera subset points to the same complete world.

Step54's ten-person measurements are not relabeled as this scene. Its installed
mesh extractor, perspective-segment code and `MeshRayIndex` are reused, without
rewriting them. The prior 125 images and their annotations stay immutable.

## Two complementary measurements

1. **Joint-center first surface**: the established half-open segment from the near
   clipping plane to the joint center. Result: same dancer, other dancer,
   environment, no hit, or excluded camera domain. **Same dancer is not visible
   joint**; a torso may be first in front of that dancer's hand.
2. **Material-sample exposure**: actual triangle centroids on registered rendered
   body/shoe meshes. At the first sample, choose centroid extrema in six signed
   object-local directions and deduplicate; keep the exact triangle vertex
   addresses and barycentric coordinates for every subsequent timestamp.
   A sample is exposed only when its own triangle is the first hit at that target.
   Earlier hits distinguish the same rendered part, another part of the same
   dancer, another dancer, and environment. Excluded camera domains and unresolved
   numerical boundaries are explicit.

The current topology is expected to produce **828 distinct material points per
world sample**, checked at all five cameras and 25 times (**103,500 surface rays**).
The code derives and verifies the count; it never assumes a desired visible count.
The same world mesh acceleration index is built once per time and shared across
all five cameras. The standalone verifier repeats the queries from the complete
stored evaluated mesh evidence.

These are **sparse geometric exposure maps**, not per-pixel segmentation masks,
visible-area percentages, anatomical visibility, or photometric detectability.
No exposed points on a sampled part does not prove that every point on that part
is invisible. The unmeasured intervals of its surface remain unmeasured. Registered
meshes include cap/attachment overlaps; hidden samples within one rendered part
are labeled `occluded_same_part`, not artificially exposed.

No observer can see an internal skeletal center merely because a nearby surface
is exposed. The complete pose and the evidence mask have separate meanings.

## Numerical and optical contract

Evaluated original Blender meshes (not MuJoCo collision proxies) provide geometry.
All room surfaces and both dancers enter the nearest-hit query. Geometry and
materials must reproduce the accepted RGB scene fingerprints at all 25 times.
The moving camera's **recorded calibration at each timestamp** defines its ray;
its initial pose is never reused for the entire sequence. No new native camera
object is needed to query an already recorded calibration.

The original **1 µm actor-geometry** and **0.002 pixel projection** tolerances and
joint-ray half-open endpoint rule stay unchanged. A surface target is a different
quantity: a triangle point at the ray endpoint. Its declared endpoint numerical
tolerance is **1e-7 m**. A coincident foreign triangle is `boundary_unresolved`,
not exposed, regardless of mesh ordering. Candidate exposed endpoints receive an
additional competing-triangle check with the same inherited triangle predicate.
No geometry or ray origin is nudged to make a sample pass.

The inherited optical profile is opaque, two-sided, pinhole geometry. Transparency,
reflections as observations, blur, rolling shutter, and detection confidence are
not modeled by these labels. Seven isolated native extraction/ray controls run
before the accepted scene is opened. The standalone verifier uses the **same**
triangle predicate: separate-process recomputation is not a second independent
algorithm, exact arithmetic, or proof against a malicious producer.

## N-view coverage, not a fake fusion model

`Supervisor.coverage(observation_ids)` unions the **same material sample IDs** at
one world/time and returns the contributing observation IDs for every exposed
point. The caller can select one or several cameras; order has no effect.
Duplicate views, different timestamps, different scenes, or alternative appearance
sessions are rejected by the same existing Catalog grouping contract.

More selected evidence can expand this geometric union; it cannot invent a view
of a surface hidden in all selected images. Empty selections produce no exposure
and require an explicit supervisor world handle. An unseen material point retains
its exact target but has **no selected geometric exposure**. The union does not
promote joint positions into directly observed state or solve camera calibration,
identity association, triangulation, metric ambiguity, or probabilistic fusion.
Related performances still cannot be split across training/evaluation merely by
changing the camera selection or scene composition.

## Output and inspection

Expected completion:

```
STEP59_ACCEPTED_INPUTS_VERIFIED images=125 source_replacements=0
STEP59_CONTRACT_TESTS_PASS ...
STEP59_WORKFLOW_CONTRACTS_PASS ...
STEP59_NATIVE_CONTROLS
NATIVE_SURFACE_CONTROLS_VERIFIED cases=7
STEP59_LOAD_EXISTING_ANIMATION_NO_RENDER
STEP59_EVALUATE_SAMPLE ...
STEP59_MATERIAL_PROBES_PER_WORLD ...
STEP59_SURFACE_QUERIES ...
STEP59_SAMPLE_WRITTEN ...
ORACLE_VIEW_EVIDENCE_WRITTEN joint_queries=8000 new_RGB_images=0
STEP59_NEAREST_HIT_RECHECK ...
ORACLE_OBSTRUCTION_SEQUENCE_VERIFIED
STEP59_RETURN_PACKAGE_CREATED ...
```

After completion:

```bash
xdg-open ~/Projects/DanceMotion/renders/occlusion_step59/index.html
```

The page plays/scrubs the same five views. Select individual cameras or no cameras.
Display modes: original RGB; joint first-surface evidence; sampled surface
exposure; complete simulator pose. The complete skeleton includes hidden joints
and is explicitly labeled privileged, not an inferred camera result. Click a
point for its target/first-object evidence. The table shows sampled coverage for
each rendered body part under the selected view union, with contributing cameras.
The viewer does not change training images and does not run a model.

The full label artifacts are under `data/occlusion_step59/`: per-time evaluated
meshes, per-time view evidence, the material-point plan, new supervisor indices,
all-view coverage, and a verification report. Images and numeric poses remain
referenced in the original sources. The new image-observation records preserve
their original values exactly; only supervisor references are enriched.

Read-only recheck (this repeats ray verification, not rendering):

```bash
cd ~/Projects/DanceMotion
python3 -B tools/occlusion_step59/dm59_verify.py --project . --check-only
```

Reader example, after successful measurement:

```bash
python3 -B tools/occlusion_step59/example_read.py --project . --views 1
python3 -B tools/occlusion_step59/example_read.py --project . --views 5
```

Return **`data/occlusion_step59_return.zip`**, the unique setup log and your page
observation. The ZIP includes numeric mesh/evidence files but does not duplicate
the 125 PNGs. On failure retain partial outputs and send the log with
`data/occlusion_step59/failure.json` and `native_failure.json` when present.

Native Blender Step59 execution has not run in the assistant workspace. Executed
algebra/file/interface and browser tests are documented separately; constructed
evidence is never claimed to be measured Step59 geometry. Your local run supplies
that native acceptance.

Implementation references:
- Blender 5.0 evaluated dependency graph and temporary mesh lifetime:
  https://docs.blender.org/api/5.0/bpy.types.Depsgraph.html
- Native mesh tessellation and triangle/vertex addressing:
  https://docs.blender.org/api/5.0/bpy.types.Mesh.html


## Preflight portability repair (r2)

Temporary fixtures own independent file bytes; they do not hard-link accepted
assets. This works when the temporary directory and project are on different
filesystems and prevents fixture corruption from altering original data.
The original 99 measurement/supervision contract tests are retained, with five
additional fixture-isolation tests. Class cleanup is registered before staging.

Preflight failures now write a unique
`data/occlusion_step59_preflight_failure.<id>.json` and print its exact path. They
do not reserve `data/occlusion_step59`, so a repaired attempt can use the normal
output name. After the workflow owns a new measurement directory, runtime failures
still use `data/occlusion_step59/failure.json`. Occupied outputs are never modified
by the guard, and reporting errors do not replace the original exception.
The setup log remains the complete child-test traceback. No native measurement,
geometry, inference, exposure semantics, or acceptance threshold changes.
