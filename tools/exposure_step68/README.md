# DanceMotion Step68 — measure exposure in the new-motion captures

The Step67 return passed its independent artifact and geometry audits. Step68
uses those same two recorded scenes and all 60 existing PNGs to measure primitive
material-point exposure and joint-center first surfaces. It then checks how the
actual camera observations contribute exposure support while preserving the
complete simulator targets.

## Run

Save the ZIP in Downloads, then run it directly with the existing system Python:

```bash
python3 -B "$HOME/Downloads/DanceMotion-Step68-New-Motion-Exposure.zip" \
  --project "/home/dflanag3/Projects/DanceMotion"
```

Change only the ZIP path if it was saved somewhere else. The launcher verifies
the archive and installs its exact contents under `tools/exposure_step68`.
There is no dependency installation or replacement of existing project source.

Use the existing **Blender 5.0.1** on PATH. These original files must still exist:

```text
scenes/physics_step67_synchronous_inspection.blend
scenes/physics_step67_cross_phase_inspection.blend
```

Their exact hashes are bound to the actual Step67 inspection and capture
receipts. Step68 requires and checks their real bytes on your machine. It does
not rebuild them from a substitute or accept a placeholder.

The run also needs the original Step67 annotations, reports, schedules, source
recordings, images, and scientific source modules. `checkpoint.json` binds 138
ordinary files plus the two native scene files. The source, image, and identity
preflight has passed here; native extraction is pending on your machine.

## Outputs and return

Successful completion prints:

```text
STEP68_CASE_VERIFIED synchronous images_reused=30 surface_queries=12420 subsets=192
STEP68_CASE_VERIFIED cross_phase images_reused=30 surface_queries=12420 subsets=192
NEW_MOTION_SURFACE_EXPOSURE_VERIFIED
STEP68_RETURN_PACKAGE_CREATED .../data/exposure_step68_return.zip
STEP68_REVIEW .../renders/exposure_step68/index.html
```

Open:

```text
/home/dflanag3/Projects/DanceMotion/renders/exposure_step68/index.html
```

Select a motion, original frame, and camera subset. The page displays the original
RGB images alongside the measured per-camera states and audited combined support.
An empty selection keeps the complete 32-joint target and contributes no current
exposed material points. Each motion remains its own scene and observation group.

Return:

```text
/home/dflanag3/Projects/DanceMotion/data/exposure_step68_return.zip
```

Include your observations on the original Step67 atlas and the new exposure
review. Your explicit Step67 visual approval has not yet been received; that
state is preserved separately from the successful technical audit.

If the run fails after claiming its output directory, it preserves partial files
and attempts to create `data/exposure_step68_failure_return.zip`. Return that
file and the terminal error. A preflight stop can occur before a failure ZIP
exists; paste the terminal output in that case. Existing outputs are refused,
and no automatic retry or overwrite is performed.

## Bounded workload

| Item | Per motion | Both motions |
|---|---:|---:|
| Existing native scenes | 1 | 2 |
| Original sampled world states | 6 | 12 |
| Existing PNGs reused | 30 | 60 |
| Complete timestamped joint targets | 192 | 384 |
| Joint-center first-surface queries | 960 | 1,920 |
| Persistent material-point addresses | 414 | 414 in each separate scene |
| Material-point queries | 12,420 | 24,840 |
| Copied evaluated mesh snapshots | 6 | 12 |
| Current-camera subset checks | 192 | 384 |
| New RGB images | 0 | 0 |
| New physics steps | 0 | 0 |

The original selections remain:

| Motion | Source frames |
|---|---|
| Synchronous arms | 1, 251, 351, 551, 901, 1401 |
| Cross-phase arms | 1, 351, 412, 551, 901, 1401 |

Every selected state uses the four original room cameras and the actual captured
`camera_sweep_001` calibration for that state. The moving camera is not recreated
inside the measurement scene. The stored native camera samples already identify
its projection and ray origin.

## How it works

The existing geometry and evidence readers remain the scientific implementation.
Step68 adds one bounded experiment orchestrator, called once for each scene.
The historical Step65 wrappers keep their ten-person, five-timestamp contract;
their gates are not weakened to make the new one-person study fit.

Before new work, Step68 rechecks the original image and native-file bytes, exact
source reconstruction, actual five-view identities, and the original capture
verification. The frozen source plan must equal the release preflight plan.

For each scene, a new Blender child runs the established native controls, opens
the existing animation, and visits the six original source frames. It checks the
same evaluated body geometry, original camera signatures, room, lighting, opaque
material profile, and captured scene snapshots. The unchanged Step54 collector
copies evaluated meshes, transforms, and Blender's tessellation. The unchanged
Step59 algorithms define persistent material addresses and perform surface rays.
The actual mesh/frustum checker verifies the retained full-body framing contract
for all five views.

The original scene file is never saved during this pass. No image render,
recording import, animation rebuild, or physics integration is requested. Before
and after every sample, snapshot and material checks bind the measurement to the
geometry that produced the original images.

After the native child exits, ordinary Python rereads the copied mesh files and
recomputes every joint and material-point query. It calls the original sample,
topology, optical-material, ray, and camera-domain checks. This is a separate
process from Blender, using the same established ray algorithm; it is not an
independent second intersection implementation.

The unchanged generic `dm65_catalog.build_catalog` then creates the existing
Catalog, Store, and Supervisor for that scene. The new experiment audit checks
all 32 subsets of the five current views at every selected timestamp. It verifies
the exact contributing observations, unsupported and unresolved points, complete
target retention, calibration references, and real PNG input bytes. Reading and
selecting observations must leave the catalog metadata unchanged.

The ordinary sensor packet still contains exactly:

```text
observation_token, stream_token, timestamp_s, width, height, png_bytes
```

Camera calibration, simulator actor IDs, complete poses, material addresses, and
surface states remain supervision. This step introduces no learned model, new
temporal reader, or network-loss experiment.

## What the labels mean

The material-point states retain the existing interpretation:

- **Exposed point:** that particular material point is the qualified endpoint of
  the first visible surface along the camera ray under the opaque-surface model.
- **Same part first:** another surface of the target's own primitive is in front.
- **Same dancer first:** another primitive belonging to the same dancer is in front.
- **Other dancer first:** a primitive belonging to another dancer is in front.
- **Environment first:** a room/environment surface is in front.
- **Outside domain:** the target is outside the supported camera domain.
- **Unresolved:** the endpoint/boundary case remains unresolved under the
  established numerical contract.

Step68 has one dancer per scene. It preserves the shared state vocabulary and
records actual outcomes; it does not require a desired exposure histogram.

The sampled component surfaces are not a unified external skin and are not
uniformly sampled surface area. A far-side point on a clearly visible torso can
be obstructed by the near side of that same torso. Overlapping components can
also hide some material addresses. Consequently, exposed-point counts must not
be called a visible-body percentage or anatomical-joint visibility.

Joint-center queries are a separate measurement. Complete hidden coordinates
remain valid simulator targets, while image-based detectability remains
unmeasured. Selecting more camera observations can add supporting material
evidence without turning every joint coordinate into an observed image feature.

## Source identity and experimental scope

The two scenes remain two distinct physical recordings. Equal timestamps and the
same `dancer_001` scene label do not make their views a single co-observation
group. Each scene has its own material plan and Catalog. Material identifiers
are interpreted within their source scene; similarly named points from different
scenes are not merged.

Both recordings preserve their Step66 source experiment and verified Step50
ancestor. They remain one related source family with split assignment
`unassigned`. Neither frame selection, camera variation, this new measurement
report, nor the two scene filenames create independent training/evaluation
episodes. Training approval remains false.

This experiment measures six saved timestamps per motion. It does not establish
continuous visibility, transition times between samples, learned pose detection,
identity association, tracking, fusion accuracy, or real-camera transfer. The
existing three- and ten-dancer results remain separate earlier experiments.

## Step67 audit carried forward

The uploaded Step67 return had 182 ordinary unique ZIP members and 181 checked
payload hashes. All 45 package files match the released Step67 ZIP. The four
source migrations and their original backups match the declared bytes, and all
12 recorded child commands exited successfully with observed exits.

Independent geometry checks reconstructed all 2,802 stored source states and
timestamps exactly, verified all 60 PNG streams and hashes, and recomputed all
1,920 joint projections. Exported world joints and projected labels matched the
shared source calculations exactly. A separate inverse-camera calculation
differed by at most about `1.61e-13` pixels. The largest returned native-witness
discrepancy was `5.9142090384310365e-05` pixels, below the existing `0.002` pixel
gate. The run reported 1,576.17 seconds elapsed.

No native `.blend` bytes were included in that return. The original all-state
native animation/reopen results remain reported native evidence; they were not
independently rerun here. Eight actual PNGs spanning both motions and all five
cameras were inspected here, with no obvious framing or scene-continuity problem
in that sample. This is separate from your pending visual observations.

The audit receipts are in `evidence/step67_return_audit.json`,
`evidence/step67_geometry_audit.json`, and `evidence/step67_review.json`.

## Release checks and reproducibility

The release evidence includes a successful cold source/image preflight, nine
actual-image witness binding tests, and fifteen Catalog/reference boundary tests.
The latter use explicitly constructed material masks to test reader semantics;
they are not new native surface measurements. Native mesh extraction and ray
rechecking remain pending until the main command runs on your machine.

Optional developer commands, from the project directory:

```bash
python3 -B tools/exposure_step68/tests/test_native_bindings.py \
  --project "$PWD" --package "$PWD/tools/exposure_step68" \
  --module-directory "$PWD/tools/exposure_step68" \
  --output /tmp/dancemotion-step68-native-bindings.json

python3 -B tools/exposure_step68/tests/catalog/test_dm68_catalog.py \
  --project "$PWD" --package "$PWD/tools/exposure_step68" \
  --results /tmp/dancemotion-step68-catalog-tests.json
```

Use fresh result paths. These optional tests do not need Blender or missing
native-file substitutes. Archived Step67 audit scripts retain their original
review-workspace input paths and are supporting evidence, not production entry
points.

The return ZIP contains the new measurements, copied meshes, catalogs, proof,
review HTML, command receipts, and complete Step68 package. The original 60 PNGs
and native scene bytes are referenced by their checked hashes and are not
duplicated. Preserve the Step67 files alongside the new outputs so the offline
review can open the original images.
