# DanceMotion Step 39 — recorded physics into the existing Blender room

## Intended result

One dancer in the existing box room replays the **actual** Step 38 arm movement.
The room, four fixed perspective camera definitions, lighting, body geometry,
shoe function and movable inspector use the existing implementation. No engine
is stepped and no authored target is substituted for the recorded state.

The default source is `data/mujoco_step38/report.json`, trial
`arm_motion_1000hz`. The recording contains 1,201 states at 100 Hz, including the
initial state at zero and the endpoint at 12 seconds. The 2,000 Hz simulation's
canonical recording is also supported and has the same 100 Hz recording clock.
Neither file contains every native integration state or the dense force traces.

## Run

Extract the package into a NEW `tools/mujoco_step39` directory, then from the
project root run:

```bash
bash tools/mujoco_step39/run.sh 2>&1 | tee data/mujoco_step39_setup.log
```

The script performs three explicit stages:

1. Install the guarded source update after pure-Python preflight tests.
2. Import the hash-bound actual recording into `data/physics_step39.json` and
   write `data/physics_step39_import_report.json`.
3. Use the existing inspection exporter to bake, save, reopen and verify
   `scenes/physics_step39_inspection.blend`. Its report is
   `data/physics_step39_inspection_report.json`.

No Python dependencies, MuJoCo, Blender, model weights or system packages are
installed. No simulation is rerun. The old recordings/scenes/reports are not
modified. Input/output folders and source backups must not be symlinks. Run only
one writer at a time. On interruption retain partial outputs and the log; a
success marker/report is not produced for an incomplete native verification.

Successful progress includes:

```text
STEP39_RECORDED_MOTION_INSTALLED
RECORDED_MOTION_SOURCE_VERIFIED
INSPECTION_BAKE ...
INSPECTION_SAVE_AND_REOPEN
INSPECTION_READBACK_CHECK ...
INSPECTION_VIEWPORT_PREFERENCE_VERIFIED RENDERED
BOX_STAGE_NATIVE_VERIFIED
RECORDED_MOTION_READBACK_SOURCE_VERIFIED
INSPECTION_SCENE_VERIFIED
```

`Loaded viewport modes: SOLID` during batch readback is expected with the existing
Blender 5.0.1 loader boundary. Open the result with the **existing explicit viewer**:

```bash
blender --disable-autoexec scenes/physics_step39_inspection.blend \
  --python src/view_inspection.py
```

That viewer activates Rendered mode after loading; it does not save the file.

## Timeline and source fidelity

All 1,201 recorded person states are copied exactly: the ID, root position,
32 parent-relative quaternion values, and original floating-point timestamps.
There is no normalizing/replacing quaternion data, root relocation into a
choreography slot, floor alignment, smoothing, decimation or target regeneration.
The renderer's established FK interprets the rotations in its ordinary way.

Frame 1 maps to time 0. Frame 1201 maps to time 12 at a 100 Hz inspection clock.
Frame timestamps retain the recorded float values in the JSON. Their difference
from the integer sample grid must be <= 1e-8 seconds; actual returned files have
only accumulation-roundoff differences. Missing samples or irregular timing are
rejected, not filled or silently resampled. This is an explicit input boundary,
not a universal importer for arbitrary asynchronous motion.

The two endpoint times span 12 seconds. An eventual N-frame constant-rate video
would hold each frame for another interval, so 1,201 frames at 100 fps would be
12.01 seconds long. This step makes no encoded video. Selecting a future sensor
frame rate or a between-sample interpolation policy is separate work; the
inspection clock does not change the fixed camera intrinsics/extrinsics.

The Blender file uses the current native sampled-transform and absolute-shape-key
animation. Exact sample locations are audited after reopening. In-between
interpolation is only a display preview, not another physics solution or verified
continuous-time state. Interactive playback may drop frames for wall-clock speed;
scrub integer frames to inspect individual samples. No guarantee of 100 fps GPU
throughput is made. This clip is not periodic; the jump at loop restart is not a
physical impulse or part of the experiment.

## The architectural correction

The previous export path conflated two different contracts:

- Authored planted-foot scenes must meet their declared exact-contact recipe.
- Recorded observations must match the recording, including imperfections.

The shared geometry measurement reports floor clearance, material-anchor motion,
room containment and framing. The authored-origin validator still applies the
original hard-floor and planted-anchor assertions. The recorded-origin validator
instead reconstructs the source from its receipt and requires exact equality.
There is no `ignore_penetration` or `fix_feet` option.

`inspection_scene.pose_state` remains the strict hard-floor input check used by
the legacy orthographic fixture. Both the bake and reopened readback use one
pure `evaluate_pose` function **after** their source validation. The same scene
builder, actor setter, shoe math, native bake and geometry auditor serve both
origins. No second renderer, simulator, runtime callback or embedded Python is
introduced.

A completed recorded trial that failed its movement criteria may also be
inspected: its source verdict is retained, not relabeled a physical success.
Incomplete trials or irregular partial clocks are outside this import profile.

## What is checked

The importer requires the completed Step 38 report and matches the actual gzip
recording, physical model and source stage against their SHA-256 references. It
also matches the current canonical FK/body/shoe definitions against those used
by the experiment. It rejects duplicate JSON keys, nonfinite states, wrong
identities, missing rotations, changed samples, unsafe paths and inconsistent
sample counts/endpoints. A report hash is traceability, not external attestation
that the physical experiment was sound.

The JSON source is read again after serialization and compared to the recording.
The native exporter validates it before construction and again after readback.
The Blender audit still uses **1e-6 m** for renderer-versus-canonical geometry;
that numerical reproduction tolerance is not a physical penetration allowance.
The existing **0.002 px** perspective projection audit is unchanged. All four
camera signatures, room surfaces, light settings and inspector independence
remain checked.

Small negative floor heights are retained. The import report's material-anchor
movement is measured from the initial sample over the **whole** clip; it is not
the Step 38 foot-drift statistic measured only after the first half-second. Their
numbers need not agree. Both describe unchanged source observations.

The model XML is hash-bound but is not compiled or simulated in this step. The
rendered deforming shoe and the articulated rigid collision sole remain different
surface representations. Their pre-existing differences are not solved by this
import. The 100 Hz canonical recording does not include contact forces, so this
step cannot attach a newly verified force label to each displayed sample.

## Files and preservation

Backed-up replacements:

```text
src/box_stage.py
src/inspection_scene.py
```

Additions:

```text
src/recorded_motion.py
tests/test_recorded_motion.py
docs/step39_recorded_motion.md
```

Existing tests are unchanged. The installer stages the changes in a temporary
project and runs the new boundary tests plus the inherited scene, inspection,
viewport, room and phrase suites. It reports a heartbeat during long tests.
Nothing is installed after a failed preflight. The installer records exact
backups and performs best-effort hash-guarded rollback; this is not a multi-file
atomic transaction, and concurrent writers are not supported.

The accepted authored scene and physics results are never rewritten. Source
JSON, `.blend`, and report outputs are create-only for normal use; reuse requires
explicit verification, not an overwrite/rebake disguised as a retry.

## Recovery and alternate complete recording

If a new export saved the `.blend` but failed readback, keep it and its log.
After diagnosing a genuine verification failure, the existing non-rebuilding
recovery can use a fresh report name:

```bash
blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python src/inspection_scene.py -- data/physics_step39.json \
  --verify-existing scenes/physics_step39_inspection.blend \
  --output-name physics_step39_rechecked --viewport-shading rendered
```

Do not lower tolerances or edit the source to get a pass. A failed export has no
new physical result to promote.

For a deliberate comparison later (not required for the first run), import the
other already-recorded trial using a fresh source/output name:

```bash
python3 -B src/recorded_motion.py --trial arm_motion_2000hz \
  --output-name physics_step39_2000hz
```

Then use the same inspection exporter and viewer. No alternative rendering path
or replay integration exists.

## Acceptance and limits

Return the terminal output, both new reports, and your observation of playback.
A screenshot near the arm-lift hold (frames 501–601) is useful. The native report
proves sampled reproduction, not visual quality, a calibrated human model,
physical correctness of every interpolated frame, multi-person dynamics, video
capture labels or training readiness. The inspector remains excluded from future
recording-camera annotations.

The assistant validation record distinguishes pure tests, actual supplied-trace
processing, and native engine execution. Native Blender is not installed in the
assistant workspace; your command is the native acceptance step.
