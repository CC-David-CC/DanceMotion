# DanceMotion Step 58 — synchronized moving-camera sequence

## Run on codiserver

Keep the accepted Step 52–57 outputs intact. Save the ZIP in `~/Downloads/`, close
other Blender sessions for this project, then run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step58-Moving-Camera-Sequence.zip"
test ! -L tools
mkdir tools/camera_step58
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step58-Moving-Camera-Sequence.zip" \
  tools/camera_step58

log="$(mktemp data/camera_step58_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"
bash tools/camera_step58/run.sh 2>&1 | tee "$log"
SH
```

Uses existing Python and Blender **5.0.1**. No packages, models, drivers or services
are installed. No physics, animation bake, new camera trajectory, lighting change,
ray query, image warp, image interpolation, or training occurs. Native Blender
renders **22 new PNGs** through the existing shared capture engine. The accepted
source `.blend` is opened in a disposable session and is never saved.

All new output names must be unused. Never delete completed or partial evidence to
bypass an occupied-output guard. Earlier three-frame moving-camera results are
reused, not resumed or overwritten. The unique log avoids overwriting earlier logs.

## Exact scope

| Item | Coverage |
|---|---:|
| Source frames | 701, 705, ..., 797 |
| Exact recorded time span | about 7.000000000000672 to 7.960000000000993 s |
| Original fixed-camera images reused | 100 |
| Accepted moving-camera images reused | 3: frames 701, 749, 797 |
| Missing moving-camera images rendered | 22 |
| Total referenced RGB images | 125 |
| Streams | 4 fixed + camera_mobile_001 |
| People | 2 recorded dancers |
| Authoritative world samples | 25 |
| Unique timestamped 3D joints | 1,600 |
| Newly rendered joint projections | 1,408 |
| All referenced image joint projections | 8,000 |
| Presentation | 25 fps, one second |

The first-to-last source sample span is about **0.96 seconds**, not one second.
Each of 25 stills is held for one display interval, yielding a one-second
presentation. No endpoint at frame 801 is appended and no physical state is
invented. This is the accepted excerpt, not a fourteen-second RGB sequence.

The same Step 57 camera request is read **at its original path and byte hash**:
`data/camera_step57/camera_request.json`. It holds initially, translates 0.6 m
with the existing quintic path and fixed look-at point, and holds at the end.
Optics, resolution, source times, bodies, placement, materials, room, light and
four original cameras are unchanged. Native geometry and camera-preservation
checks cover all 25 path samples again before the missing images render.

## One capture engine; a sparse work request is not a video

The old CLI's three-frame `--frames` smoke contract is left unchanged. The capture
schedule now also accepts a versioned **capture-work request** with an explicit
camera inventory and ordered original-sample list. Its presentation rate may be
null. This lets the 22 missing, nonuniform samples be captured together without
pretending those 22 samples form a uniform video.

Historical `dancemotion.capture_schedule_request.v1` inputs retain their original
four-camera, uniformly spaced presentation contract. Both input contracts are
validated into the **same existing capture_schedule representation** and executed
by the **same capture.py loop**. The work-request camera list must match the
independently validated camera request; it cannot create an undeclared camera,
replace a fixed camera, select the inspector, or bypass pose checks.

Exactly two shared files are hash-guarded, backed up and replaced:

```
tools/capture_step40/capture_core.py
tools/capture_step40/capture_schedule.py
```

The capture loop, projector, native camera evaluator, numerical tolerances,
geometry, observation reader, causal-history reader and existing tests are not
replaced. Backups are retained under
`data/source_backups/step58-capture-work-...`; the explicit receipt is
`data/step58_capture_work_installation.json`. Migration is guarded per-file with
best-effort rollback, **not** an atomic multi-file transaction or writer lock.
Unknown source edits or a mixed installation stop rather than being overwritten.

The Step 57 tool's bootstrap pins the earlier shared-source versions. Its prior
artifact and receipt remain preserved; do not rerun that old installer or its
old bootstrap over this migrated source. Step 58 binds both accepted artifacts
and the explicit two-file migration. The underlying old capture contracts still
pass the unchanged capture and sequence tests.

## Reference-only composition

No combined native capture is fabricated. The completed sequence index references
three verified sources:

- the original fixed-camera sequence;
- the accepted three-image mobile smoke capture;
- the new 22-image mobile batch.

The original 103 observation records, image paths, byte hashes, opaque observation
IDs, stream IDs, supervision bindings, and world targets are preserved. New mobile
observations join the **same** existing mobile stream. There is one 25-sample world
truth table, not one world per view. Calibration for each mobile observation points
to the actual sampled native camera in the capture that produced that image.

The unchanged Step 55 Catalog and Step 56 TemporalReader check all 775 nonempty
five-camera subsets and 8,125 input-order permutations. Three 25-tick histories
exercise all views, the moving view alone, and the original fixed views alone.
Their image-only inputs still contain just PNG bytes, dimensions, exact permitted
synchronized time and opaque routing tokens. Poses, calibration, identities and
world labels are supervisor-only. Routing tokens are not model features.

First-surface supervision remains **not_measured** for this two-person sequence.
No ten-person occlusion labels are borrowed. This does not estimate camera motion,
perform learned association or fusion, produce new motion performances, validate
human biomechanics, or fix the earlier fall-impact model.

## Expected progress

```
STEP58_CONTRACT_TESTS_PASS tests=64
STEP58_PREFLIGHT_PASS
STEP58_CAPTURE_WORK_INSTALLED
STEP58_REUSE_READY fixed_images=100 mobile_images=3 missing_mobile_images=22
CAPTURE_CAMERA_PATH_CHECK ...
CAPTURE_CAMERA_TRAJECTORY_NATIVE_VERIFIED samples=25
CAPTURE_RENDER 1/22 ...
...
DECLARED_CAMERA_CAPTURE_RENDERED
SAMPLED_CAMERA_SMOKE_VERIFIED
STEP58_FIVE_VIEW_INDEX_WRITTEN observations=125 world_samples=25
MOVING_CAMERA_SEQUENCE_VERIFIED
STEP58_RETURN_PACKAGE_CREATED ...
```

The inherited `SAMPLED_CAMERA_SMOKE_VERIFIED` marker describes the verified sparse
work batch, not a claim that 22 irregularly selected images are a regular video.
The final Step 58 marker establishes the complete **reference-composed 25-sample
sequence**. The 1 µm geometry and 0.002-pixel native projection limits remain
unchanged. Old and new batches must preserve original object/material signatures;
native camera representation is checked using its existing declared tolerance.

## Inspect the synchronized views

After final completion:

```bash
xdg-open ~/Projects/DanceMotion/renders/camera_step58/index.html
```

The page starts with all five views. Play, pause, step or scrub with the common
cursor. Choose **Moving camera only** for a closer look at the hold–move–hold
progression, or **Four original fixed views**. Reverse changes display order only.
Privileged skeleton overlays are off by default; turn them on to check alignment.
The Supervisor section includes the time-specific mobile calibration separately.

The browser decodes a complete selected view set before publishing any part of a
sample. Rapid seeks discard obsolete requested displays; one missing/corrupt image
stops the viewer with the last complete sample retained. At most three selected
sample sets plus an in-flight load are cached. Smooth real-time throughput remains
a local check; exact sample inspection is available by scrubbing. Looping jumps
back to the beginning and is not a continuous physical trajectory.

The page is a privileged operator diagnostic, not a training-input serialization.
It displays packets generated by the unchanged Python temporal reader, rather
than implementing another temporal inference engine. Browser display requests
and asset prefetch are not claims about a model's causal input boundary.

## Outputs and return

```
data/camera_step58/                     # work request, plan, catalog, trace, report
renders/camera_step58/index.html        # five-view synchronized operator player
data/capture_step58_missing/            # 22-frame native batch annotations/report
renders/capture_step58_missing/         # 22 new original RGB PNGs
data/camera_step58_return.zip          # new evidence and reference hashes
```

The ZIP contains new evidence and images; prior accepted images and world files
are referenced by their hashes rather than duplicated. Return
`data/camera_step58_return.zip`, the uniquely named setup log, and your playback/
overlay observation. On a stop, preserve partial files and return the log with
`data/camera_step58/failure.json` and `data/capture_step58_missing/failure.json`
when present. A failure before output creation may have only a log.

A completed run can be rechecked read-only:

```bash
python3 -B tools/camera_step58/dm58_verify.py --project . --check-only
```

Do not rerun `run.sh` simply to inspect a completed sequence; it intentionally
refuses occupied destinations before doing additional work.

## Validation boundary

The package tests use the actual accepted 103 images, recorded states, camera
request and native Step 57 audit. Missing-camera PNGs and their per-image native
witnesses are explicitly constructed for contract and UI tests. They are **not**
evidence that the 22 native views were rendered here. The local command must
complete native Blender capture and verification on codiserver.

See the separately delivered validation record and test-evidence archive for
executed counts, fresh-extraction testing and the precise native-execution limit.
