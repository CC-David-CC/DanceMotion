# DanceMotion Step 57 — a declared moving recording camera

## Scope

Add one prescribed recording camera to the accepted two-dancer scene **in memory**.
The existing four recording cameras, inspection camera, room, materials, lighting,
recorded bodies, identities and timestamps remain unchanged. Capture three genuinely
new viewpoints at original frames **701, 749 and 797**, and compare them with the
matching twelve accepted fixed-camera images. This first run is a smoke test, not
a 25-frame moving-camera video, a new physics experiment, or learned fusion.

The package integrates with the existing Step 40 capture loop, projection and
verification code and the unchanged Step 55 Catalog and Step 56 TemporalReader.
There is one native render call site. The old static-camera capture format and
strict fixed-camera checks remain supported. A versioned sampled-camera format
records calibration **at each original timestamp** for declared additions.

## Run on codiserver

Save the ZIP in `~/Downloads/`. Keep previous sources/results intact.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step57-Moving-Camera.zip"
test ! -L tools
mkdir tools/camera_step57
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step57-Moving-Camera.zip" \
  tools/camera_step57

log="$(mktemp data/camera_step57_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"
bash tools/camera_step57/run.sh 2>&1 | tee "$log"
SH
```

Use the existing Python and Blender **5.0.1**. No dependencies are installed. Native
Blender rendering is required for the three new images. No simulation, controller,
ray measurement, motion reconstruction, keyframe bake or `.blend` save is invoked.
Close other Blender sessions for this project before running; the source migration
has no concurrent-writer lock.

An occupied tool/output name is not a reason to delete previous work. This workflow
refuses occupied outputs. Preserve partial evidence and return the failure log.

## Exact declared camera motion

`camera_mobile_001` remains one stream throughout. It looks at the fixed world point
`[0, 0, 1]`; it does not track actual dancer motion or refit its framing.

| Samples from the accepted 25-frame sequence | Position behavior |
|---|---|
| Indices 0–4, approximately 7.00–7.16 s | Hold at `[4.0, -4.0, 2.2]` m |
| Indices 4–20, approximately 7.16–7.80 s | Translate smoothly to `[3.4, -4.0, 2.2]` m |
| Indices 20–24, approximately 7.80–7.96 s | Hold at `[3.4, -4.0, 2.2]` m |

The exact stored timestamps, not the rounded display values, define the knots.
Between knots the translation uses `10u³−15u⁴+6u⁵`. Repeated-position segments
represent stationary periods; a one-knot trajectory is constant. Outside a
multi-knot trajectory's declared time interval, evaluation fails rather than
silently extrapolating. Orientation follows the same fixed-target camera basis.

Optics remain a 20 mm lens, 36 × 20.25 mm sensor, horizontal fit, zero shift,
1280 × 720 resolution and the accepted clipping values. Motion blur, depth of
field, lens changes, distortion and rolling shutter are outside this first profile.
This is a synthetic prescribed trajectory, not a physical camera-holder model.

## Qualification before rendering

The pure geometry check covers all **25 accepted sequence timestamps**: the camera
center stays at least 0.20 m from the room and conservative dancer bounding boxes;
projected body-box corners retain at least 3% image margin and valid depth.
These are saved-sample checks, **not continuous swept-volume collision proof**.

The native pass opens the accepted `.blend` and checks those same 25 times.
Original evaluated-object fingerprints must match the accepted fixed-camera image
witnesses. Adding the new camera may change only the newly declared camera
object. Fixed cameras, original transforms, material settings and lighting are
checked again. Camera calibration is sampled from Blender after applying each
declared pose and checked against the independent mathematical trajectory.

The original geometry tolerance remains **1 µm** and native projection tolerance
**0.002 pixels**. The additional camera's matrix/clip values have a separately
explicit **2e-6 component tolerance** for native representation; this does not
relax the original fixed cameras' exact-signature checks.

The capture then renders only three new PNGs: **3 × 2 dancers × 32 joints = 192
new projected labels**. Frames 701/749/797 correspond to the start, middle and end
of the trajectory. These three images do not establish smooth video playback.

## Unified shared-code migration

Six existing files are backed up and replaced:

```
tools/capture_step40/capture.py
tools/capture_step40/capture_core.py
tools/capture_step40/capture_schedule.py
tools/capture_step40/verify.py
tools/capture_step40/dependencies.json
src/lighting_study.py
```

One new shared module is added:

```
tools/capture_step40/capture_cameras.py
```

The capture boundary accepts a hash-bound camera request. The shared schedule
records the declared camera inventory instead of assuming four rendered slots.
The verifier checks time-sampled calibration through the same projector and body
truth. The nonlighting fingerprint helper accepts an explicit original-object
inventory so an added camera can be checked without pretending it was in the
source scene. Its default behavior remains unchanged. Dependency hashes record
the deliberate helper migration.

The installer accepts only the known before-state, or the complete installed
state with its receipt and exact backups. Unknown edits and mixed states stop.
It stages new and inherited tests before changing the real project, keeps exact
backups under `data/source_backups/step57-camera-sampling-...`, and writes
`data/step57_camera_sampling_installation.json`. Replacement is per-file with
best-effort rollback, not an atomic project transaction. Historical receipts are
not rewritten to erase the source migration.

All existing tests and observation readers remain unchanged. No `.blend`, prior
capture, physics source, scene, annotation or prior index is overwritten.

## Observation interface

The new diagnostic catalog contains **15 observations**: 12 reused fixed images
and three moving-camera images, in five streams at three world times. The existing
four streams and observation IDs remain identical. The fifth stream has one stable
identity and three explicit camera-sample references.

All **93 nonempty camera subsets** and **975 input-order permutations** are checked.
The shared temporal reader receives the three sparse ticks without retiming them.
World-target IDs are reused directly from the accepted two-person Step 56 catalog.
Camera selection and movement do not create new world states or performances.

Image-only input remains PNG bytes, dimensions, permitted timestamp, and opaque
routing tokens. Exact camera calibration, identities and labels remain supervisor
metadata. First-surface supervision is **not_measured**, with no copied ten-person
occlusion data. No learned camera-motion estimation, tracking or fusion occurs.

## Completion and inspection

Expected markers include:

```
STEP57_PREFLIGHT_PASS
STEP57_CAMERA_SAMPLING_INSTALLED
STEP57_CAMERA_PATH_MATH_VERIFIED samples=25
CAPTURE_CAMERA_PATH_CHECK ...
CAPTURE_CAMERA_TRAJECTORY_NATIVE_VERIFIED samples=25
CAPTURE_RENDER 1/3 ...
...
DECLARED_CAMERA_CAPTURE_RENDERED
SAMPLED_CAMERA_SMOKE_VERIFIED
DECLARED_MOVING_CAMERA_SMOKE_VERIFIED
STEP57_RETURN_PACKAGE_CREATED ...
```

Open the completed comparison:

```bash
xdg-open ~/Projects/DanceMotion/renders/camera_step57/index.html
```

Select each of the three source frames, toggle privileged skeleton overlays,
switch to the moving view alone and reverse display order. The four fixed views
are the original accepted images. Camera calibration is shown separately as
supervision. There is no Play button: these are three sparse captures, not a
finished moving-camera sequence.

No new `.blend` is saved; opening the old scene in the GUI will not show the new
camera. The trajectory is evaluated only in the disposable capture process.

A read-only recheck, after completion, is:

```bash
python3 -B tools/camera_step57/dm57_verify.py --project . --check-only
```

## Outputs and return

```
data/camera_step57/                    # request, plan, catalog, report
renders/camera_step57/index.html       # five-view still comparison
data/capture_step57_smoke/             # native annotations and shared report
renders/capture_step57_smoke/          # three new PNGs, unmarked
data/camera_step57_return.zip         # new evidence, original files referenced
```

Return `data/camera_step57_return.zip`, the uniquely named setup log, and your
observation of the new view and overlays. On a stop, preserve partial results and
return the log with `data/camera_step57/failure.json` and
`data/capture_step57_smoke/failure.json` when present. A failure before output
creation may have only the setup log. Do not rerender prior checkpoints.

## Validation boundary

Tests use your actual accepted source states, fixed images and calibrations.
Native-witness contract tests explicitly construct `.blend` placeholders and test
PNGs; these do not establish native moving-camera geometry or imagery. Native
Blender execution must pass on codiserver before this checkpoint is accepted.
See the separate delivered validation record and test evidence for executed counts.

Implementation references: Blender 5.0 Camera and Object Python API documentation:
https://docs.blender.org/api/5.0/bpy.types.Camera.html
https://docs.blender.org/api/5.0/bpy.types.Object.html
