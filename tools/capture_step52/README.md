# DanceMotion Step 52 — recorded dancer instances

## First run: two people, full animation, twelve-image smoke test

Use codiserver and the current DanceMotion project, after accepted Step 51. Save
`DanceMotion-Step52-Recorded-Dancers.zip` under `~/Downloads/` and run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step52-Recorded-Dancers.zip"
test ! -L tools
mkdir tools/capture_step52
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step52-Recorded-Dancers.zip" \
  tools/capture_step52
bash tools/capture_step52/run.sh \
  2>&1 | tee data/capture_step52_setup.log
SH
```

Do not rerun historical installers. The new tool and output paths must be unused.
Do not delete old results to bypass a guard. Run only one writer and do not edit
sources concurrently. No system packages, Python dependencies, MuJoCo simulations,
training, network operations, or changes to existing recordings are performed.
The existing Python and Blender **5.0.1** execute the import/export/capture.

The default instances are:

| Scene identity | Original trial | Constant world XY translation |
|---|---|---|
| `dancer_001` | `whole_left_1000hz` | `(0, -1.2)` metres |
| `dancer_002` | `whole_right_1000hz` | `(0, +1.2)` metres |

Both original source person IDs are `physics_dancer_001`. They remain recorded
as provenance, not reused as colliding scene identities. The two original trials
were simulated separately. This package neither manufactures the second trial by
mirroring the first nor runs interacting physics.

The full new scene contains **1,401 original samples per person**, a fourteen-second
span at 100 Hz: **2,802 person states**. Frame 1 corresponds to time zero and frame
1401 to the recorded endpoint. Between-frame interpolation in Blender is only a
preview; it is not newly simulated or collision-certified motion. Loop restart is
not a physical event.

The first capture is **three samples × four cameras = twelve RGB PNGs**, not 24:
each image includes both dancers. Source frames **401, 751, 1101** correspond to
nominal times 4.0, 7.5 and 11.0 seconds. Exact stored floating-point timestamps
are retained. There are **192 distinct timestamped 3D joints** and **768
joint-to-image projections**. All original PNGs remain unmarked.

## One representation for 1–10 people

`dancemotion.recorded_instances_request.v1` contains a list of instances. Every
entry explicitly names its scene ID, report, trial, and constant XY translation.
No automatic numbering, count-dependent rearrangement, scaling, mirroring,
vertical offset, phase change, looping, or retiming is accepted. Unknown fields
are rejected. The list must have 1–10 unique scene IDs.

One common `load_recorded_trial` / `read_recording` boundary validates the same
complete canonical trace envelope for historical singleton imports and new
instances. New scenes use `motion.model = recorded_instances.v1`. The original
single-person schema stays readable because it is persisted experiment evidence,
not because the renderer needs a second single-person processing path.

The compiler creates the same ordinary `scene.v1` frame/person records consumed
by the existing exporter. Each root receives its declared XY translation once.
Its Z coordinate and all 32 local quaternions are copied unchanged. All instance
source clocks must agree **exactly** at every sample. Merely having the same nominal
rate is insufficient; this version does not round, resample, pad or trim clocks.

The descriptor contains a deduplicated, hash-bound recording registry and the
instance list. Stable recording IDs derive from the report/trial/source digest,
not list position. Reordering or removing entries cannot rename, reposition or
change the other entries. Several instances may reference one recording, but
that does not turn a repeated performance into independent motion diversity.

The image manifest retains the existing v2 camera/schedule structure and adds
`recording_instances` for composition sources. Every timestamped person's 3D
record contains an explicit `recording_sample` reference: source recording ID,
source person ID, original sample index, and exact original timestamp. Image
person IDs refer to those same records. The source registry also retains original
trial names, file hashes, body-definition hashes, and placement transforms.

The source ID, scene ID and pixel coordinates are generator-supplied ground truth,
not image-based detection, tracking or inferred association. They remain supervisor
labels rather than inputs automatically granted to a future observer.

## Geometry and cameras

The room, lights, camera poses, intrinsics, 1280×720 resolution and independent
inspector retain the accepted Step 51 specifications. No crop, camera fit, zoom,
brightness correction or hidden neighboring-actor suppression is performed.
Native camera signatures must match the accepted one-person readback.

The existing shared surface and room auditor checks every sampled person state.
Its conservative axis-aligned actor boxes must have at least **0.2 m** separation;
all actors must remain in the room and inside every fixed camera's **5% margin**.
A rejected placement is not automatically moved until it passes. Box separation
is sufficient but conservative: an arrangement with overlapping boxes may be
rejected even if its actual meshes do not intersect.

No collision response between replayed people is computed. Separation is checked
at every saved 100 Hz sample, not continuously between samples. Thus this is a
noninteracting scene-composition test, not partner contact, shared balance,
pushing, or a multi-agent dynamics experiment. Source mechanical and impact-model
limitations remain, including the earlier failed fall-impact qualification.

The existing **1 micrometre native geometry** and **0.002 pixel projection** limits
remain unchanged. Small recorded floor penetrations remain in the geometry;
no floor snap or smoothing is allowed. Geometric containment and projected joint
centres do not establish visibility. Shadows and view-dependent darkness remain
part of the unchanged scene lighting.

## What changes on disk

After successful staged preflight, the guarded installer backs up and replaces
exactly six existing files:

```
src/recorded_motion.py
src/box_stage.py
tools/capture_step40/capture_core.py
tools/capture_step40/sequence_preview.py
tools/capture_step40/sequence_player.js
tools/capture_step40/dependencies.json
```

The importer gains the instance-list source boundary. The box-stage dispatcher
recognizes that source under its existing recorded-state audit. The capture core
removes singleton counters and validates provenance for every person. Previews
label scene IDs on the separate overlay; their shared camera clock remains the
same. The dependency manifest records the changed source hashes.

**The renderer, animation baker/readback, camera construction, capture render
loop, scheduler, projection mathematics, simulator, controllers, geometry, and
existing tests are not replaced.** Existing output files are not rewritten.
Historical capture receipts still describe their original source hashes; this
migration does not relabel or rewrite prior evidence.

Exact backups and a migration receipt go under `data/source_backups/` and
`data/step52_instances_installation.json`. Publication is guarded per-file
replacement with best-effort rollback, not an atomic multi-file transaction or
filesystem lock. Unknown edits are preserved and cause a stop. Repeated install
checks validate the installed bytes, receipt and backups instead of overwriting.

## Progress and first inspection

Expected markers:

```
STEP52_PREREQUISITES_CHECKED
STEP52_PREFLIGHT_PASS
STEP52_INSTANCES_INSTALLED
RECORDED_INSTANCES_SOURCE_VERIFIED
STEP52_RECORDINGS_AND_PLACEMENTS_VERIFIED
INSPECTION_BAKE ...
INSPECTION_SAVE_AND_REOPEN
INSPECTION_READBACK_CHECK ...
INSPECTION_SCENE_VERIFIED
STEP52_ALL_PERSON_SAMPLES_NATIVE_VERIFIED
CAPTURE_RENDER 1/12 ...
...
FIXED_CAMERA_SMOKE_VERIFIED
RECORDED_INSTANCES_SMOKE_VERIFIED
STEP52_RETURN_PACKAGE_CREATED ...
```

Inherited STEP40 and inspection messages are expected: the existing pipeline
still executes the work. Preflight emits progress during longer tests. No success
is implied until the appropriate completed marker.

After `RECORDED_INSTANCES_SMOKE_VERIFIED`, inspect the full animation and stills:

```bash
cd ~/Projects/DanceMotion
blender --disable-autoexec scenes/physics_step52_inspection.blend \
  --python src/view_inspection.py
xdg-open renders/capture_step52_smoke/index.html
```

Close Blender to return to the terminal. Both dancers should move differently
while staying separated. Move the inspector as needed without altering recording
cameras. In the still viewer, toggle overlays and check `dancer_001` and
`dancer_002` against both bodies across all views. IDs are drawn only in the
viewer, not on the raw images or body materials.

## Then capture the synchronized excerpt — no rebake

When the full animation and still overlays look correct, run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
bash tools/capture_step52/sequence.sh \
  2>&1 | tee data/capture_step52_sequence.log
SH
```

This rechecks and reuses the accepted two-person `.blend`. It does not rebuild the
scene or re-render the smoke images. It selects source frames
**701, 705, …, 797**, nominally **7.00–7.96 seconds**, through all four cameras.
The same shared 25 fps presentation schedule yields **100 images**, **1,600
unique timestamped 3D joints**, and **6,400 image projections**. One second of
presentation contains 25 held samples; first-to-last physical sample span is
0.96 seconds. The extra 8.00-second endpoint is not appended.

After `RECORDED_INSTANCES_SEQUENCE_VERIFIED`:

```bash
xdg-open ~/Projects/DanceMotion/renders/capture_step52_sequence/index.html
```

All four panels share one play/scrub clock. Both IDs stay attached to their
source states; the player rejects missing, duplicated or mismatched scene IDs.
The actual real-time display rate depends on the browser; scrubbing is exact
sample inspection. No observer, learned identity tracker or visibility classifier
is being evaluated here.

## Counts 1–10 without another implementation

The package contains `examples/instances_01.json` through `instances_10.json`.
These use fixed established room slots; truncating or reordering the list does
not change remaining placements or IDs. They alternate the two retained source
recordings rather than claiming ten independently simulated performances.

Only the default two-person workload is requested by the commands above. A
subsequent explicit run can use, for example:

```bash
# Later, not part of the first two-person acceptance run:
bash tools/capture_step52/run.sh --output-name step52_ten \
  --instances tools/capture_step52/examples/instances_10.json
bash tools/capture_step52/sequence.sh --output-name step52_ten
```

Every output name must be fresh. Native memory, rendering, and playback of ten
1401-sample actors remain to be qualified locally. Mathematical tests of all
counts are not a claim that the ten-person native workload has already run.

## Return and recovery

Return the terminal output and `data/step52_smoke_return.zip` after the first
stage, or `data/step52_sequence_return.zip` after completing both stages, plus
your visual observation. Each packet includes the composed source, original
source recordings, hash-bound reports, all images/labels for its own capture,
and the standalone viewer. The native `.blend` and dense physics telemetry are
excluded; the native file hash/readback evidence is retained.

On failure, keep all partial outputs and return the applicable log plus
`data/step52/smoke_failure.json` or `data/step52/sequence_failure.json`, and any
`data/capture_step52_*/failure.json`. Errors before a work directory is created
cannot write a sidecar. No replay of a failed partial export, automatic source
repair, or deletion-based retry is prescribed.

## Validation boundary

See the delivered validation JSON and evidence ZIP for tests actually executed
in the assistant workspace. The original single-person decoder output remains
exactly equal for the supplied old recordings. All two-person source samples are
checked against the two real source recordings. Population/identity properties
cover 1–10; the full ten-person sampled placement audit also covers every smaller
unchanged subset. Capture corruption tests use explicitly constructed native-file
witnesses and blank PNGs, not fabricated Blender output.

The assistant workspace has no Blender executable or `bpy` module. **New native
export, render, and local GUI/visual acceptance have not run here.** Codiserver's
command supplies those results. No interacting physics, continuous collision
certificate, new motion performance, human anatomy/impact validation, or
training-data approval is implied by source composition or mathematical tests.
