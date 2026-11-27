# DanceMotion Step 51 — actual whole-body recording into Blender and synchronized labels

## Result and boundary

Use the accepted Step 50 `whole_left_1000hz` physical recording, without a new
simulation. Preserve all **1,401 saved canonical states** and original timestamps
in one new fourteen-second Blender inspection scene. Use the existing scheduled
capture engine for **25 selected samples × four fixed cameras = 100 RGB PNGs**,
matching 3D/2D geometric annotations, and the existing synchronized overlay player.

One dancer; same room, lighting and fixed rig. No retargeting, camera refitting,
pose normalization, smoothing, floor snapping, scene-slot relocation, duplicated
actors, controller changes, package installation, physics, or model training.

## Run on codiserver

Save `DanceMotion-Step51-Whole-Body-Capture.zip` in `~/Downloads`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step51-Whole-Body-Capture.zip"
test ! -L tools
mkdir tools/capture_step51

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step51-Whole-Body-Capture.zip" \
  tools/capture_step51

bash tools/capture_step51/run.sh \
  2>&1 | tee data/capture_step51_setup.log
SH
```

The wrapper uses installed `python3` and **Blender 5.0.1**. It neither invokes
MuJoCo nor installs anything. Run a single writer and do not edit project sources
or inputs during execution. All new tool/data/render/scene output names must be
unused. Existing sources, accepted recordings and scenes are not overwritten.
Two declared shared-source files are migrated after preflight, as described below.

## Stages of this run

1. Check the actual accepted Step 50 report, selected canonical recording, model,
   stage source, previous verified camera receipt, runtime hashes and output paths.
2. Run tests on a staged source copy, then install the narrow importer update with
   exact backups. No source replacement occurs after a failed preflight.
3. Invoke the existing `src/recorded_motion.py` with the selected report/trial. It
   reads ACTUAL states, not desired targets, and publishes `physics_step51.json`.
4. Invoke the existing `src/inspection_scene.py`: bake all samples once, save a new
   `.blend`, reopen it, check all body/shoe samples and four cameras. The existing
   1 micrometre native geometry tolerance remains unchanged.
5. Bind a capture schedule to the new scene's SHA256. Invoke the existing Step 40
   capture engine, already generalized in Step 41, on the verified native scene.
6. Run the existing independent file/geometry/temporal verifier in a separate
   Python process, then create the combined return packet with exact file hashes.

No separate renderer, FK implementation, projection formula, simulator, annotation
format, or HTML player is introduced. The workflow module only orchestrates the
existing components and checks source/artifact bindings. Its copied receipt and
file checks are not cryptographic authentication of an untrusted renderer.

## Narrow shared-source migration

The original recorded-motion importer recognizes the Step 38 experiment receipt.
The Step 50 whole-body receipt has a different versioned experiment schema but
uses the SAME complete canonical trace envelope and fields. The importer now
recognizes both known receipt schemas and decodes them through one `compile_import`
and one `read_recording` path. Unknown receipt versions remain rejected. No
per-motion state conversion or alternative parser is added.

Only these existing files are backed up and replaced:

```
src/recorded_motion.py
tools/capture_step40/dependencies.json
```

The second change records the updated importer's exact digest; every other capture
dependency digest is unchanged. Original pose/clock validation, return-to-source
comparison, complete-trial requirement, and model/body/stage hashes are unchanged.
Behavioral failure and file fidelity remain separate: the shared importer can
still preserve a COMPLETE failed movement without relabeling it a success.
This particular Step 51 workflow is explicitly bound to the accepted Step 50 trial.

The scene builder, native exporter, geometry auditor, fixed camera definitions,
renderer, capture schedule model, verifier, viewer, physics/controller code and
all existing tests stay byte-for-byte unchanged. Earlier Step 39 source JSON
still reconstructs exactly. Historical installer receipts describe historical
bytes; do not rerun older installers to revert this update.

Exact source backups go under `data/source_backups/step51-recording-input-<UTC>/`.
`data/step51_recording_installation.json` identifies both before/after digests and
the backup. Repeated install checks the installed bytes, receipt and exact backups;
it does not rewrite them. Publication is guarded per-file replacement with
best-effort rollback, NOT an atomic multi-file transaction or writer lock.
Concurrent source edits are preserved rather than overwritten during rollback.

## Two explicit clocks

Full inspection timeline: **100 Hz**, frame 1 = recorded time 0, frame 1401 =
nominal recorded time 14. Original float timestamps are retained, not rounded.
The `.blend` retains every saved sample. Between-sample interpolation is a display
preview, not another simulation or verified continuous-time trajectory. Interactive
throughput is not guaranteed to be 100 fps; integer-frame scrubbing is exact.

Capture: **source frames 701, 705, ..., 797**. These are original 100 Hz samples at
nominal times **7.00, 7.04, ..., 7.96 seconds**, selected without interpolation.
The entire source remains present in Blender; we are not rendering the whole clip.

At this interval the legs are rising, the leading shoulder is lowering, the
delayed arm is raised, and the torso is turning. It is a bounded integration
excerpt of a richer movement, not a claim that one second is enough training data.

Presentation rate: **25 fps**. First-to-last nominal sample span = **0.96 s**;
25 stills each held for 0.04 s = **1.00 s presentation**. Source frame 801 at 8 s
is excluded, not appended as a 26th frame. Source frame numbers never become the
presentation frame index, and exact source timestamps are retained in annotations.

Fixed camera order: `room_NE`, `room_NW`, `room_SW`, `room_SE`. All four are
**1280 × 720** and share the same recorded state at each capture index. Sequential
wall-clock rendering does not change the common simulation timestamp. Each image
and each four-view group is checked for the same evaluated scene state.
The independent `inspection_camera` is never a recording sensor.

## Image labels and quality boundaries

The same schema-v2 annotations store calibration, person identity, recorded pose,
32 canonical world-space joint centers, their 2D pixel coordinates and camera-axis
depth. Count: **800 distinct sample/joint positions and 3,200 image projections**.
Original RGB PNGs remain unmarked. The geometric overlay exists only in the viewer.

Coordinates retain the existing right-handed +X right, +Y forward, +Z up world;
pixel origin is the top-left IMAGE EDGE with pixel centers at (column+0.5,row+0.5).
The native projection limit remains **0.002 pixels**. Joint centers can be hidden
inside the mannequin; `in_image` and `within_clip` are not visibility. Visibility,
occlusion inference, detection, tracking, segmentation and learned perception are
not evaluated or fabricated.

The original lighting is unchanged, including darker body silhouettes from some
views. No camera-specific brightening, crop, zoom or lens adjustment occurs. Motion
blur and depth of field remain disabled in this instantaneous pinhole capture.
The room-sized camera framing stays unchanged even though there is one person.

Recorded sway, foot drift and small negative floor clearances survive export.
Rigid collision soles and deforming visual shoes remain different surface models.
Renderer-to-recording fidelity is not a new physical model qualification. The
known fall-impact penetration problem is unchanged. No training readiness claim.

## Expected progress

```
STEP51_PREREQUISITES_CHECKED
STEP51_PREFLIGHT_PASS
STEP51_RECORDED_INPUT_INSTALLED
RECORDED_MOTION_SOURCE_VERIFIED
STEP51_RECORDING_AND_SCHEDULE_VERIFIED
INSPECTION_BAKE ... 1401/1401
INSPECTION_SAVE_AND_REOPEN
INSPECTION_READBACK_CHECK ...
BOX_STAGE_NATIVE_VERIFIED
RECORDED_MOTION_READBACK_SOURCE_VERIFIED
INSPECTION_SCENE_VERIFIED
STEP51_FULL_RECORDING_NATIVE_VERIFIED
STEP51_CAPTURE_PLAN_VERIFIED ... images=100
STEP40_LOAD_EXISTING_ANIMATION_NO_BAKE
CAPTURE_SAMPLE 1/25 frame=701 ...
CAPTURE_RENDER 1/100 ...
CAPTURE_IMAGE_SAVED ...
FIXED_CAMERA_CAPTURE_RENDERED
FIXED_CAMERA_SEQUENCE_VERIFIED
WHOLE_BODY_IMAGE_LABEL_PIPELINE_VERIFIED
STEP51_RETURN_PACKAGE_CREATED ...
```

Inherited Step 39/40 markers are expected because their implementations are reused.
Every render prints progress before and after the image. No wall-clock estimate is
implied by the source timestamps or fourteen-second simulated-motion span.

## View results

After final completion, open the full animation:

```bash
cd ~/Projects/DanceMotion
blender --disable-autoexec scenes/physics_step51_inspection.blend \
  --python src/view_inspection.py
```

The existing viewer activates Rendered shading after loading without saving. Move
the independent inspector closer as needed. Frames 401–601 show the bent hold;
frames 701–801 show overlapping rise/arm/torso movement; frame 1401 is the endpoint.
Do not save manual camera or body changes over the hash-verified capture scene.
A jump at replay restart is not a physical event or a seamless choreography loop.

Open the four-camera sequence:

```bash
xdg-open ~/Projects/DanceMotion/renders/capture_step51/index.html
```

One Play/Pause control, one shared scrubber, speed control, and geometric overlay
toggle drive all four views. The one-second excerpt can be slowed or frame-stepped.
The existing player is not replaced. Raw PNGs remain separately available.

## Outputs and return

```
data/physics_step51.json
data/physics_step51_import_report.json
scenes/physics_step51_inspection.blend
data/physics_step51_inspection_report.json
data/step51/plan.json
data/step51/schedule.json
data/step51/report.json
data/capture_step51/annotations.json
data/capture_step51/report.json
renders/capture_step51/index.html
renders/capture_step51/*.png                    # exactly 100 selected images
data/step51_return.zip
```

Return **`data/step51_return.zip`**, terminal output, and observations of full Blender
playback and synchronized image/overlay playback. The ZIP includes full canonical
source and original selected recording, report/model/stage bindings, native import
and inspection reports, all 100 images, annotations, viewer and an archive manifest.
It omits the large `.blend` and dense physical traces; their relevant hashes and
native readback evidence are retained.

On failure, preserve all partial outputs. Return `data/capture_step51_setup.log`,
`data/step51/failure.json` and `data/capture_step51/failure.json` when present.
An error before output creation cannot write its sidecar. Do not delete files,
relax tolerances, alter source states or overwrite a partially saved `.blend` to
force a retry. A saved scene can later be diagnosed/rechecked with the existing
non-rebuilding inspection command; no automatic unchecked resume is provided.

## Delivery validation boundary

See the external validation JSON and test evidence for exact executed results.
Source/import tests use the actual supplied whole-body recording. Capture contract
fixtures deliberately use blank PNGs and constructed native witnesses in isolated
temporary directories; they are NOT rendered images or native Blender evidence.
The previous accepted recording, image verifier and sequence tests are run unchanged.

Blender is not installed in the assistant workspace. No new native export,
render, or GUI playback is claimed before the codiserver run. The user execution
is the native acceptance step, followed by operator visual review.
