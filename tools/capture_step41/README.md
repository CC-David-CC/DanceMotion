# DanceMotion Step 41 — synchronized multi-camera sequence

## The bounded result

Use the accepted Step 39 native animation and the shared Step 40 camera capture
engine to produce **25 original samples through four fixed cameras: 100 RGB PNGs**.
One shared schedule binds timestamps, image ordering, 3D truth, camera projections,
and the offline synchronized player. No new physics, target replacement, scene
reconstruction, camera refit, source-state edits, interpolation, or model training.

Default source: `data/physics_step39.json`, accepted by
`data/physics_step39_inspection_report.json`. Default output: `capture_step41`.
The person remains `physics_dancer_001`. The movable inspector is excluded.

## Run on codiserver

Save `DanceMotion-Step41-Multicamera-Sequence.zip` in `~/Downloads/`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step41-Multicamera-Sequence.zip"
test ! -L tools
mkdir tools/capture_step41

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step41-Multicamera-Sequence.zip" \
  tools/capture_step41

bash tools/capture_step41/run.sh \
  2>&1 | tee data/capture_step41_setup.log
SH
```

The new tool and output directories must be unused. Run only one writer. No
package/network/FFmpeg installation occurs. Node and Playwright are NOT needed
on codiserver. Existing `python3` and Blender 5.0.1 are used, as in Step 40.
No .blend, upstream report, source recording, old image or annotation is overwritten.

## The schedule — two clocks, never two sources of truth

`schedule.json` is an explicit capture request bound to the original source digest.
The original recording remains at 100 Hz and the Blender timeline is not retimed.
Select source frames **301, 305, 309, ..., 397**: every fourth original sample.
Their nominal recorded instants are **3.00, 3.04, ..., 3.96 seconds**. Exact original
floating-point times are preserved in both sample and image records.

The presentation clock starts at zero with **25 frames per second**. Thus the
first-to-last nominal sample span is **0.96 seconds**, while showing each of the
25 stills for 0.04 seconds gives **1.00 second of presentation**. Frame 401 / time
4.00 s is deliberately NOT included as a duplicate endpoint or 26th frame. This is
not a continuous exposure over [3,4): it is an instantaneous sampled sequence.

The same source sample is evaluated for all four views at each capture index.
Rendering may take place sequentially in wall-clock time; that does not change
simulation time. PNG filesystem modification times are not sensor timestamps.

For each capture index there must be exactly `room_NE`, `room_NW`, `room_SW`, and
`room_SE` in that order. Output filenames retain source frame numbers, not newly
renumbered source frames. The presentation index is a distinct field.

## Architectural change

The old implementation assumed exactly three samples in several checks. That
assumption is now restricted to the bounded three-still `--frames` smoke entry
point. The shared reader, renderer and verifier consume an explicit sample schedule;
coverage counts are derived from that schedule and the camera/joint inventory.

Backed-up replacements in `tools/capture_step40/`:

- `capture_core.py`
- `capture.py`
- `verify.py`

Additions to that same shared runtime:

- `capture_schedule.py`
- `sequence_preview.py`
- `sequence_player.js`

No project `src/`, simulator, body definition, existing test file, or Step 40
`run.sh` is changed. The original 49 capture tests run unchanged against staged
updates before installation. New sequence tests exercise the same shared verifier.
The installer rejects unexpected local edits, takes exact backups, and performs
hash-guarded best-effort rollback after an installation error. This is not a
multi-file atomic transaction or a concurrent-writer protocol.

New capture manifests use `dancemotion.fixed_camera_geometric_capture.v2` because
an explicit schedule and ordering/synchronization contract are now required.
The 3D/2D/calibration field meanings stay the same. The existing Step 40 v1 files
and accepted outputs are preserved, not rewritten or silently upgraded. The
original Step 40 ZIP retains the v1 verifier for archival reproduction; the
updated verifier is for new v2 captures. The old three-still command still works
with a fresh output name, producing a v2 sparse schedule without an invented fps.

## What is preserved

All four native camera poses and intrinsics, 1280×720 full-frame images, lighting,
materials, motion, and image settings are inherited unchanged. The single actor
remains small in the full-room framing. No zoom/crop/relighting is introduced.
Capture uses 128 EEVEE samples and the same shadow settings. Motion blur and depth
of field are disabled for the same instantaneous pinhole profile. The original
.blend is opened and evaluated, not rebuilt, rebaked or saved.

Original source times and person states are authoritative. 3D joint centers use
the existing FK; projected coordinates retain top-left IMAGE-EDGE coordinates,
with pixel centers at (column+0.5, row+0.5). Depth is camera-axis Z, not range.
`in_image` and `within_clip` do not mean visible. Visibility, segmentation,
occlusion and learned detection/tracking remain unevaluated.

The 1 µm renderer-to-source geometry tolerance, 0.002 px native projection
comparison, and separate tiny derived-label roundoff tolerances are unchanged.
Small physical penetration or sway is not fixed by the renderer.

## New temporal checks

The verifier recomputes the complete 25×4 Cartesian coverage, original states,
exact timestamps, clock spacing, presentation indexing/duration, and image order.
It rejects duplicate/missing images, a camera offset by one sample, reordered
frames, changed clocks, substitution of an ideal pose, or an extra endpoint.
Each sample's four views must have identical evaluated-scene snapshot hashes,
in addition to each image's existing before/after snapshot match. Native body,
shoe, room and calibration checks remain active at every selected sample.

The result contains **800 distinct timestamped 3D joint positions** and **3,200
joint-to-image projections**. They are simulator geometric truth, not measured
landmarks or evidence that every joint is observable in the pixels.

## Expected progress

```text
STEP41_CAPTURE_SCHEDULE_INSTALLED
STEP41_SEQUENCE_PLAN_VERIFIED
STEP41_NATIVE_SEQUENCE ...
STEP40_CHECK_VERIFIED_INPUTS
STEP40_LOAD_EXISTING_ANIMATION_NO_BAKE
BOX_STAGE_CAMERA_CHECK ...
CAPTURE_SAMPLE 1/25 frame=301 ...
CAPTURE_RENDER 1/100 ...
CAPTURE_IMAGE_SAVED 1/100 ...
...
FIXED_CAMERA_CAPTURE_RENDERED
STEP41_INDEPENDENT_FILE_AND_TEMPORAL_VERIFICATION
FIXED_CAMERA_SEQUENCE_VERIFIED
Images: 100 | Joint projections: 3200 | Unique 3D joints: 800
CAPTURE_RETURN_PACKAGE_CREATED .../data/capture_step41_return.zip
```

Inherited `STEP40_...` messages are expected because there is one capture engine.
Progress is printed before and after each still. The success report is not
published when required images or native checks are missing.

## Outputs and synchronized viewer

```text
data/capture_step41/annotations.json
data/capture_step41/report.json
renders/capture_step41/*.png          # 100 original full-frame RGB files
renders/capture_step41/index.html    # separate synchronized review tool
data/capture_step41_return.zip        # annotations, report, viewer, PNGs, schedule
```

After verification completes:

```bash
xdg-open ~/Projects/DanceMotion/renders/capture_step41/index.html
```

One play/pause button and scrubber drive all four panels. Previous/Next moves one
capture sample (four original recording frames). Overlay is a separate display
operation; original PNG bytes remain untouched. The player first decodes a whole
four-camera sample and publishes all four panels together in one drawing task.
It retains at most three decoded quartets plus one in flight, rather than holding
all 100 decoded images indefinitely. A failed image stops playback rather than
silently substituting another frame. Rapid user seeks discard obsolete results.

The browser player is a review aid, not a sensor clock. Under load it may show
fewer display updates to keep up with presentation time; every original output
PNG and label remains saved and individually available through the scrubber.
Changing preview speed does not alter timestamps or annotations. Looping is
explicit and off initially: the end-to-start jump is a playback boundary, not
continuous physical movement. No MP4 encoding or independent video clocks are
introduced in this step.

The return ZIP contains 104 files and keeps project-relative paths so the HTML
still finds the original images after extraction. Return that ZIP and the terminal
output, plus observations of camera synchronization and the overlay.

## Failure and recovery

Keep partial output and logs. Do not erase a failure or edit tolerances to force a
pass. If the native capture stops, return `data/capture_step41_setup.log` and
`data/capture_step41/failure.json` when present. Native process crashes can leave
only the log and partial PNGs. This version does not resume partial image renders.

After a complete `FIXED_CAMERA_CAPTURE_RENDERED` but before a successful report
was written, the same independent verifier can finish without rerendering:

```bash
python3 -B tools/capture_step40/verify.py \
  --project . --output-name capture_step41 --bundle
```

Existing `report.json` or return ZIP is not overwritten. A failed packaging step
after report publication is preserved for diagnosis rather than triggering a
second render. Re-running the installer alone detects an exact already-installed
payload without replacing it; the main run still rejects occupied capture outputs.

## Evidence boundaries

The package validation identifies pure tests, original-source arithmetic,
constructed PNG/native fixtures, installer tests, and JavaScript/browser tests
separately. Native Blender is unavailable in the assistant workspace: the new
100-image rendering has NOT occurred there. User execution is the native
acceptance step. Browser tests use constructed imagery, not a fabricated render.

This establishes only the declared one-second four-camera capture schedule on one
recorded mannequin. It does not establish the complete 12-second video, independent
multi-person dynamics, collision recovery, real-camera synchronization errors,
learned tracking, visibility, new repertoire, or bulk-training readiness.
