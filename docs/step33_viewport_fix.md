# DanceMotion Step 33 — viewport boundary and readback recovery

## What the new operator evidence established

The 39-case primitive probe passed native Blender 5.0.1 construction and save/reopen
checks, with maximum error 4.660948726730655e-7 m under the unchanged 1e-6 m limit.
The full phrase reached all 192 sample readback checks, then failed in
verify_viewports. It had not yet completed the subsequent room checks or published
a successful full-scene report.

This is not a new body-transform failure.

## Root cause, not an exception to hide the error

Blender 5.0.1 source, view3d_space_blend_read_data, deliberately changes OB_RENDER
to OB_SOLID when loading a file. A stored request for Rendered shading is not the
same thing as an active rendered viewport after load.

Primary source:
https://raw.githubusercontent.com/blender/blender/v5.0.1/source/blender/editors/space_view3d/space_view3d.cc
Function: view3d_space_blend_read_data, approximately lines 1488–1492.

The old exporter had an impossible round-trip assertion. The corrected boundary:

- Export/readback checks the saved requested preference and scene-light/World flags,
  records the loaded shading modes without modifying them, and runs geometry,
  room, camera and source-integrity checks.
- The separately, explicitly invoked viewer activates and strictly checks the
  requested live shading mode AFTER file load. No loader callback, automatic
  script execution, embedded code, driver, or frame handler is added.
- Strict live checks still reject SOLID when RENDERED is requested. This is not
  an assertion being weakened to accept the wrong runtime state.
- A saved preference check is never reported as proof of live rendering or pixels.

The previously delivered tests are unchanged. Their strict live-mode test still
passes. The new tests cover loader normalization, persisted metadata, mandatory
native check orchestration, failures, and read-only recovery of existing artifacts.

## Changes

Replace with backup: src/inspection_scene.py.
Add:
  src/view_inspection.py
  tests/test_inspection_viewports.py
  tests/blender_inspection_viewports.py
  docs/step33_viewport_fix.md

No changes to render_scene.py, primitive_transforms.py, choreography, source JSON,
room, lights, meshes, camera rig, baked geometry, audit tolerances or old tests.
The existing bake_samples and verify_loaded functions are unchanged.

## Run after the already installed geometry fix

Save dancemotion_step33_viewport_fix.py under ~/Downloads/. From the project root:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

python3 -u ~/Downloads/dancemotion_step33_viewport_fix.py --apply \
  2>&1 | tee data/step33_viewport_fix_install.log

blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python tests/blender_inspection_viewports.py -- \
  2>&1 | tee data/step33_viewport_probe.log

blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python src/inspection_scene.py -- \
  data/phrase_step33.json \
  --verify-existing scenes/phrase_step33_inspection_fixed.blend \
  --output-name phrase_step33_inspection_rechecked \
  --viewport-shading rendered \
  2>&1 | tee data/phrase_step33_inspection_rechecked.log
SH
```

The native probe uses a temporary factory scene, not the dancer animation. It
records the loader's behavior and checks explicit live-setting activation and
negative controls. It does not render an image or certify GUI performance.

Recovery reopens the existing failed-export artifact with file-script execution
disabled. It verifies source provenance and clock; runs the existing all-sample
body/shoe and fixed-camera checks; then checks the room, lighting, perspective
camera parameters and projections against the canonical room specification.
The inspector-independence test moves/restores only in-memory state.
The source JSON and .blend bytes are hashed before/after.
Neither is regenerated, copied, edited, or saved. Only a fresh report is written.

An ordinary export and an existing-file recovery converge on the same readback
functions. This is not a parallel geometry-validation implementation.

Do not run an old choreography installer, regenerate phrase_step33.json, delete
the failed .blend, or change the tolerance. The original repaired .blend filename
stays the same; the new report is:
  data/phrase_step33_inspection_rechecked_report.json

Expected markers:
  STEP33_VIEWPORT_FIX_INSTALLED
  VIEWPORT_BOUNDARY_NATIVE_VERIFIED
  INSPECTION_VERIFY_EXISTING_NO_BAKE
  INSPECTION_VIEWPORT_PREFERENCE_VERIFIED RENDERED
  BOX_STAGE_NATIVE_VERIFIED
  INSPECTION_SCENE_VERIFIED

The report records animation_rebuilt=false and live_mode_verified=false.
That last value is deliberate: a headless metadata check is not GUI activation.

## Open the verified animation with scene lighting

```bash
cd ~/Projects/DanceMotion
blender --disable-autoexec scenes/phrase_step33_inspection_fixed.blend \
  --python src/view_inspection.py
```

The explicitly passed external script checks the loaded export's role and active
inspector, reads its stored preference, applies it to the current 3D spaces and
strictly checks it. It does not change time, object transforms or the camera, does
not rebuild the scene, and does not save. It prints:
  INSPECTION_VIEWPORT_READY RENDERED

No add-on install or automatic Python execution is needed. A plain double-click
or a plain `blender file.blend` can still open Solid because Blender chooses that
on load. Use the explicit viewer or manually choose Rendered.

The recovered .blend still contains its old informational README; recovery does
not rewrite file bytes just to update text. This guide and the new report explain
the corrected viewing boundary. New exports include corrected instructions.

Scrub/play samples 1–192, orbit with the inspector, and inspect arm sweeps, torso
turns, foot attachment and shadows. This is an operator visual/throughput check.

## Repeat and failure handling

All new report paths must be unused. Do not run concurrent writers. A failure
publishes no success report; retain its log. For a deliberate repeat, use another
--report name for the native probe and another --output-name for recovery.
Existing `.blend` and source paths do not change.
--verify-existing accepts only ordinary .blend files under project/scenes and
rejects symlinks and parent traversal. Existing orthographic scene recovery
requires its independent --reference-observations; room recovery uses the source
stage specification instead.

The guarded installer validates captured source hashes, stages its tests, records
a backup and installs only the declared files. Failed writes use content-guarded
best-effort rollback. This is not a multi-file atomic transaction.

## Evidence limits

The authoring workspace has no installed Blender runtime. Pure tests and mocked
orchestration are not native Blender execution. The native probe and full recovery
above are the operator acceptance steps. No render, GPU image quality, GUI playback,
physical realism, training, or new capture data is claimed by the offline checks.
