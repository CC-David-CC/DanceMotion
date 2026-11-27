# DanceMotion Step67 — capture the newly qualified motions

Step66's returned evidence passes the independent recording and provenance checks.
This handoff replays its two new qualified performances through the established
Blender scene and camera pipeline. It produces a **60-image atlas** for native
verification and visual review.

## Run

Keep the downloaded ZIP intact and run it with the existing system Python:

```bash
python3 -B "$HOME/Downloads/DanceMotion-Step67-New-Motion-Capture.zip" \
  --project "/home/dflanag3/Projects/DanceMotion"
```

If the browser saved the ZIP elsewhere, change only its path. The launcher checks
the ZIP inventory and file hashes, installs its exact contents under
`tools/motion_step67`, and runs the single project runner. Do not extract it over
the project root.

The run requires the accepted project inputs and **Blender 5.0.1 on PATH**. It uses
the existing Python standard library and project source. It installs no packages,
downloads no models, and runs no MuJoCo simulation or training job. The actual
Step66 report and canonical recordings must remain in `data/mujoco_step66`.

The importer and all output names are fixed by this experiment. Existing results
are preserved. A second run stops if Step67 capture outputs already exist; return
the existing success or failure evidence instead of removing it to force a retry.

## What to open and return

After the terminal prints `NEW_MOTION_FIVE_CAMERA_ATLAS_VERIFIED`, open:

```text
/home/dflanag3/Projects/DanceMotion/renders/motion_step67/index.html
```

The atlas shows the original RGB images. Its links open the existing fixed-camera
and moving-camera joint-overlay viewers separately. Inspect the changed arm
coordination, initial and final resting states, camera framing, and alignment of
the projected joints with their intended parts of the mannequin.

Return this file with your observations:

```text
/home/dflanag3/Projects/DanceMotion/data/motion_step67_return.zip
```

Expected final terminal lines include:

```text
STEP67_CASE_VERIFIED synchronous images=30
STEP67_CASE_VERIFIED cross_phase images=30
NEW_MOTION_FIVE_CAMERA_ATLAS_VERIFIED
STEP67_RETURN_PACKAGE_CREATED .../data/motion_step67_return.zip
STEP67_REVIEW .../renders/motion_step67/index.html
```

If execution fails after capture work begins, the runner preserves partial
outputs and attempts to create:

```text
/home/dflanag3/Projects/DanceMotion/data/motion_step67_failure_return.zip
```

Return that failure ZIP and the terminal error. A stop before any capture output
is created may have no failure ZIP; return the terminal output in that case.
The runner owns its subprocesses until they exit and records their exit codes.
It does not automatically retry or overwrite the failed attempt.

## Experiment

Each atlas is one actual Step66 physical performance, reconstructed from its
complete 100 Hz canonical recording. The native physics integration rate for the
two selected recordings was 1 kHz. Each recording contains 1,401 original states
over approximately 14 seconds. The two 2 kHz candidate trials remain qualification
witnesses in the Step66 evidence; this step does not render them again.

| Case | Actual native source trial | Selected existing source frames | Images |
|---|---|---|---:|
| Synchronous | `synchronous_arms_1000hz` | 1, 251, 351, 551, 901, 1401 | 30 |
| Cross-phase | `cross_phase_arms_1000hz` | 1, 351, 412, 551, 901, 1401 | 30 |

There are five images at each selected state: `room_NE`, `room_NW`, `room_SW`,
`room_SE`, and `camera_sweep_001`. Total coverage is **60 images, 384 distinct
timestamped joint targets, and 1,920 image-joint projection checks**.

`selection.json` freezes the frame numbers, zero-based canonical row indices,
native integration indices, exact stored timestamps, source hashes, and reasons
for each selected state. The selection includes initial and final rest, motion
phases, and the observed configuration furthest from the earlier left/right
recordings under the recorded joint-angle comparison. This is a small witness
atlas, not an exhaustive pose collection.

The importer copies every source pose and timestamp exactly, with the declared
scene identity `dancer_001` and zero XY translation. Root height and all rotations
are retained. The source states are not smoothed, retimed, interpolated into new
source samples, or edited into new poses. Sparse atlas frames have no claimed
uniform playback frame rate.

### Cameras

The four fixed cameras retain the accepted box-stage calibration, optics, and
lighting. The fifth camera follows an explicitly prescribed world-space sweep:

- Initial location: `[-2.0, -4.5, 1.3]` metres.
- Final location: `[2.0, -4.5, 1.3]` metres.
- Fixed look target: `[0.0, 0.0, 1.0]` metres.
- Optics: copied from the accepted `room_NE` calibration.
- Timing: exact first and last timestamps of the original recording, using the
  existing fixed-target quintic-translation camera model.

This is a declared camera path. Camera-pose estimation and actor-following control
are not being evaluated. The existing camera checker evaluates room clearance,
body-bound clearance, clipping, and the requested 3% full-body image margin at
**all 1,401 saved states of each recording**. It does not certify continuous
swept-time clearance between stored states.

Independent source-side checks passed before this release. The smallest measured
full-body image margin was 36.37% across the fixed views and 26.86% for the moving
view. The moving camera remained at least 1.3 m from room surfaces and 4.3516 m
from the conservative body bounds at the checked samples. These measurements are
in `evidence/camera_bounds_validation.json`; they are mathematical checks over
the supplied source geometry, not a native Blender render result.

## Verification on your machine

The runner follows the existing production path:

1. Check the accepted source hashes and the exact four-file migration state.
2. Copy the required inputs into an isolated temporary project. Exercise the
   proposed importer, the original qualification aggregation, legacy receipt
   reconstruction, frozen frame selection, and full saved-state geometry.
   This preflight refuses native-engine imports and performs zero renders.
3. Back up and install the declared source changes. Rebuild the plan from the
   actual project and require it to equal the staged preflight plan.
4. Import each qualified recording using `src/recorded_motion.py`.
5. Build, save, reopen, and check its native scene using
   `src/inspection_scene.py`. Reuse the unchanged Step63 full-recording verifier:
   1,401 source states, all 32 joints, the original fixed-camera signatures, and
   the established native geometry and projection tolerances.
6. Capture the six selected states with the four fixed cameras, then with the
   prescribed moving camera, using the original Step40 capture code. The moving
   capture binds to that case's newly verified fixed-camera annotations.
7. Run the original capture verifier in a separate Python process for each
   capture. Recompute annotations, check native witnesses and PNG bytes, and
   compare the exact preview mapping.
8. Join fixed and moving observations through the current generic Step65
   identity consumer. Require the same original world truth, exact time, complete
   five-view grid, and preserved source ancestry.
9. Publish the atlas and report, recheck all declared inputs, and reread every
   return-ZIP member for CRC and SHA256 integrity before printing success.

The two new `.blend` files stay in `scenes/`. Their byte hashes and full native
readback reports are included in the return evidence. Capture opens those scenes
without rebuilding animation, stepping physics, or saving a camera-modified copy.
The runner checks that the saved scene bytes did not change during capture.

## Four source changes

The existing recording decoder already handles the actual canonical row format.
Step66 has a distinct report schema and completion status, and explicitly names
its Step50 parent. The migration expresses those facts in the existing importer
and shared identity path.

| Project file | Change |
|---|---|
| `src/recorded_motion.py` | Recognize Step66's real completed-receipt contract; verify its bound parent report; retain source ancestry; expose one shared lineage-token function. |
| `tools/capture_step40/dependencies.json` | Bind the new importer hash. |
| `tools/crowd_step65/dm65_catalog.py` | Use that shared lineage-token function in the existing fixed/moving observation join. |
| `tools/crowd_step65/SHA256SUMS.json` | Bind the changed generic consumer module. |

`migration.json` contains the exact before/after hashes. The package includes the
exact old fixtures and replacement bytes. Unrecognized local edits or a mixed
migration state cause a stop. Backups are created under:

```text
data/source_backups/step67-recording-lineage-<UTC timestamp>/
```

The installation receipt is `data/step67_recording_installation.json`. Publication
is guarded per file, with best-effort rollback of still-owned bytes on failure.
It is not a multi-file filesystem transaction or a lock against concurrent edits.
The installer preserves changed or removed files while attempting recovery of
the other owned files.

Historical experiment reports and recorded motion files are retained unchanged.
Legacy unparented imports produce the same descriptors and receipts. Step66's
two new motions keep their direct recording and experiment identities plus the
verified Step50 ancestor identity. The existing split validator rejects putting
these related sources into different training and test splits. All remain
`unassigned`; there is no automatic training-data approval.

## Accepted Step66 evidence

The supplied `mujoco_step66_return.zip` was 33,553,964 bytes and had SHA256:

```text
a5db68c624308370162decbeb35c12eb2cef5c71f5e1dd7fd001ec6657976760
```

Its report records all six trials completed, all 32 existing checks passed for
each trial, and 126,000 native integration steps in 2,621.46 seconds. The returned
package source bytes match the released Step66 package.

The independent audit checked all 8,406 canonical states and reran the unchanged
canonical clearance checks. Both regression canonical recordings and their
returned observation/controller review subsets match the accepted Step50 files
byte for byte. The two native prefix reports additionally report exact agreement
over 42,002 dense states. Full dense streams remain on your machine, so those
dense comparisons and dense extrema were not independently rescored here.

The new 1 kHz candidate recordings include achieved configurations that differ
from every sampled old left/right pose by up to 14.872 degrees for synchronous
arms and 11.983 degrees for cross-phase arms, under the recorded maximum
local-joint geodesic metric. This establishes additional sampled configurations
within the same related source family, not an independent motion dataset.

The user message `visually looks good` is retained in
`evidence/step66_acceptance.json` as a separate observation. Step66's returned
package does not contain a new rendered atlas. That observation is not recorded
as approval of the future Step67 images.

## Scope and release evidence

Step67 checks that the newly qualified physical recordings can pass through the
established native image pipeline with faithful source poses, clocks, cameras,
and provenance. Visibility, learned pose detection, identity association,
tracking, camera estimation, fusion, and generalization remain unmeasured by
this atlas. There is no new occlusion classification or Catalog measurement set.

The included release evidence distinguishes the independent return audit,
actual-source import tests, a cold source preflight, the independent camera
bounds check, and handoff boundary tests. Native Blender execution of Step67
remains pending until you run the command above.

The release passed 18 import/ancestry tests and 15 installation, rollback,
subprocess, and return-archive boundary tests. A separate HTML metadata check
verified all 60 raw-image slots and their relative links using explicitly labeled
fixtures; it produced no new image or visual-acceptance result. The executable
ZIP entry point was exercised through its missing-engine stop without changing
any of the 54 bound experiment inputs. These local checks and the native run you
perform are separate evidence.

The historical import test source and fixtures are retained under
`tests/import_lineage`. To rerun that optional developer check against a complete
project, use explicit input roots and an output outside the immutable package:

```bash
python3 -B tools/motion_step67/tests/import_lineage/test_import_lineage.py \
  --project /home/dflanag3/Projects/DanceMotion \
  --step66-root /home/dflanag3/Projects/DanceMotion \
  --step65-root /home/dflanag3/Projects/DanceMotion \
  --results /tmp/dancemotion-step67-import-tests.json
```

The main runner already performs its required cold preflight. The optional tests
need the historical Step52/63/64 sources and Step65 annotations in the project;
their constructed metadata cases are explicitly identity-contract tests, not
native image evidence. Archived independent-audit scripts under `tests/archive`
preserve the exact code used in the review workspace, including that workspace's
input paths; they are supporting evidence rather than production entrypoints.
