# DanceMotion Step 31 — a bounded box-room stage

## What this update is for

Build a navigable, sampled animated box-room export containing 1 through 10
instances of the existing dancer. The recording rig is defined once for the
maximum layout, not fitted to the selected actor count. The inspector is separate.
There is no training, learned-model evaluation, dataset-sufficiency claim, or
new dance repertoire in this step.

The full room is 16 x 12 x 4 metres internally: floor, four opaque walls and a
ceiling. The dimension choice is an initial named fixture, not a user requirement.
The ten positions occupy five columns and two rows. Counts use a stable prefix
of center-out positions; adding dancers does not relocate existing IDs.

`--people` accepts the integers 1 through 10. `--choreography unison` gives all
actors the same existing releve phase; `staggered` uses the three existing phase
groups cyclically. It does NOT generate ten independent choreographies.
No coaches, spectators, entry/exit, locomotion, camera movement in recordings,
corrupted frames, or unsynchronized streams are introduced.

## Architecture and the camera change

The source is the existing `dancemotion.scene.v1` canonical per-frame state,
with an explicit `stage` field containing a named box-room profile. The same
`render_scene.build_scene`, `make_actor`, `set_actor`, `inspection_scene.bake_samples`
and `verify_loaded` functions construct, animate and check the bodies and shoes.
`stage_scene.py` owns only the environment adapter and room-specific native checks;
it does not implement another body or animation model.

The old six-camera test scene is preserved as a regression fixture. Existing
files, renders, reports and `.blend` outputs are not overwritten. The NEW room
uses FOUR identical ideal perspective cameras at fixed interior corners:
20 mm lens, 36 mm sensor width, horizontal sensor fit, 1280 x 720 square-pixel
images, zero shift, 0.05--100 m clipping. All four share the same intrinsics;
their fixed locations/orientations differ. Those specifications are identical
for every supported count and phase arrangement. No per-actor recording cameras
or truth-fitted crops are created in this room.

This is a deliberate new camera profile, not an unnoticed migration of the old
orthographic calibration. The original capture command cannot yet emit this
profile's observations or room-surface rays. It rejects room scenes BEFORE
creating output files. Use the inspection exporter for this step. Supporting
perspective capture and room-aware surface annotation is a later bounded task;
do not bypass the guard or feed perspective cameras to the old lifting solver.

This version supports the named profile, not arbitrary hand-edited room/lens
values. A modified profile is rejected, rather than accepted without appropriate
framing, containment, or camera checks. Actor count and phase arrangement are the
intentionally supported controls.

## Lighting and viewing

The room includes a single neutral four-area-light setup and a node-based world,
with EEVEE as its rendering engine. Body and room materials have explicit shader
base colors. It is NOT a validated illumination-variation dataset.

The GUI opens in SOLID shading for inexpensive navigation. Solid shading is an
inspection preview, not the room's scene-light illumination. Rendered shading can
be selected for a local preview of the configured lights. No lighting-image test
or photometric realism is claimed by the current geometry checks.

The inspector starts inside the closed room, looking toward the dancers, using
its own lens datablock. You can move it independently. Going through an opaque
wall may show its exterior: walls are not hidden only for the inspector. The
viewport controls and timeline remain those used in Step 30. UI locks protect
fixed objects from accidental editing but are not an authorization boundary.

## Install and generate the ten-person checkpoint

Save the updater as `~/Downloads/dancemotion_step31_box_stage.py`.
From `~/Projects/DanceMotion`:

```bash
python3 ~/Downloads/dancemotion_step31_box_stage.py --apply
python3 src/box_stage.py --people 10 --choreography staggered --output-name box_stage_10

blender --factory-startup -b -t 2 --python-exit-code 1 \
  --python src/inspection_scene.py -- \
  data/box_stage_10.json --output-name box_stage_10_inspection
```

Do not pass `--reference-observations` for the new room. The old observation file
belongs to a different scene and a different camera model.

Expected markers, only if the corresponding checks actually pass:

```text
STEP31_BOX_STAGE_INSTALLED
BOX_STAGE_SOURCE_VERIFIED
BOX_STAGE_NATIVE_VERIFIED
INSPECTION_SCENE_VERIFIED
```

Open the export:

```bash
blender scenes/box_stage_10_inspection.blend
```

Other counts/phase arrangements use the same path and a fresh name, for example:

```bash
python3 src/box_stage.py --people 1 --choreography unison --output-name box_stage_1
blender --factory-startup -b -t 2 --python-exit-code 1 \
  --python src/inspection_scene.py -- \
  data/box_stage_1.json --output-name box_stage_1_inspection
```

Generated outputs refuse occupied names. A failed export can leave a `.blend`
without a verified report. Keep that evidence and use a new output name for a
retry; a file's mere existence is not acceptance. No concurrent edits/exports
with the same output name should occur.

## What changes

Backed-up replacements: `src/render_scene.py`, `src/inspection_scene.py`.
Additions: `src/box_stage.py`, `src/stage_scene.py`, `tests/test_box_stage.py`,
`docs/step31_box_stage.md`.

The guarded updater checks the Step 30 source hashes, stages complete replacement
modules and tests them, then backs up both changed files. It does not install
packages, access a network, render images, train, or alter old generated data.
The multi-file installation is not an atomic transaction; rollback is
best-effort and content-guarded so later changes are not blindly overwritten.

## Checks and their limits

The new pure tests run complete source checks for all 20 combinations of actor
count and phase arrangement. They enforce persistent IDs, exact prescribed
motion, floor clearance, four planted material anchors per person, wall/ceiling
containment, separating body boxes, and camera framing. Camera rig hashes must
be identical across all 20 combinations. They also reject invalid profiles,
corrupted samples, missing actors/times and unsafe output paths.

The native exporter saves and reopens the `.blend`, then uses the existing audit
at all 96 source samples. It checks fixed camera signatures and moves the actual
inspector to confirm other object transforms do not change. Room-specific native
checks inspect six room surfaces and four lights, compare camera poses/intrinsics
to the profile, and compare analytical pinhole projections to Blender's camera
projection for every joint/sample/camera. At ten actors this is 122,880 projection
checks. These are construction checks, NOT observer performance evaluation.

The assistant environment has no Blender runtime available. Pure tests and
installer checks do not substitute for native execution. The operator command
above is the native acceptance step. GUI smoothness, navigability, actual
scene-light appearance and visual acceptance require the local operator.

No physically valid dance, balance, support forces, self-collision freedom,
anatomical realism, perceptual landmark visibility or learned reconstruction is
established. Conservative disjoint boxes establish only separation between
these actor surfaces. Between-sample native interpolation is a preview; the
canonical checks remain at the original sample times.

## Return evidence

Return terminal output, `data/box_stage_10_inspection_report.json`, and one
screenshot showing the room and dancers. A failure should return
`data/box_stage_10_inspection.log`; do not relax checks to force a pass.

## Primary references used for this implementation

- Blender 5.0 Camera API: https://docs.blender.org/api/5.0/bpy.types.Camera.html
- Blender 5.0 Workbench introduction: https://docs.blender.org/manual/en/5.0/render/workbench/introduction.html
- Blender 5.0 lights: https://docs.blender.org/manual/en/5.0/render/lights/light_object.html
