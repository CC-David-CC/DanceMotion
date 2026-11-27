# DanceMotion Step 28 — the first calibrated 2D-to-3D baseline

## Checkpoint earned: Step 27

David's local run rendered all 96 frames through six cameras and verified 576
images, 55,296 projections, 49,536 evaluated shoe vertices, and 19,296 rendered
body primitives. The reported maximum projection discrepancy was
0.0009080382853 pixels; maximum shoe-vertex and body-transform discrepancies
were 5.954911448e-8 m and 3.270526205e-7 m. Render time was 89.4164 seconds.
These are synthetic implementation-consistency measurements.

The supplied front and central-shoe MP4 files independently decode as 96 frames
at 24 fps, lasting 4.0 seconds. Their SHA-256 values match the operator's log:

- front: `fbe485c1b8e987aa5593e6616dbe79fe90df19693761aaa571390ea5af02c335`
- shoe_dancer_002: `45c5215a6dcde953338543c9d01cb13492442a5b642854b116a1de61d807d645`

Decoded-frame inspection shows staggered rises, a peak hold, return to flat,
continuous shoe deformation, and stationary distal shoe outlines. No obvious
pose reset, disappearing component, or camera movement appeared in those two
clips. The other four views are supported by the operator's numerical report.
This is a completed prescribed kinematic sequence, without a dynamics, balance,
self-intersection, trained-perception, or real-world accuracy claim. Playback
in the user's local media player remains the user's observation to report.

## Why this step comes next

The earlier roadmap put broader scene cases immediately after temporal
rendering, with an oracle geometry baseline alongside later learning. We bring
that baseline forward to exercise the inverse boundary using the existing
verified scene. It can expose camera, conditioning, timestamp, or truth-leakage
errors before those are entangled with a detector.

The earned result will be a separate solver reconstructing all 9,216 joint
centers from paired 2D coordinates and calibrated ordinary front/diagonal views.
This changes no body, shoe, pose generator, renderer, or physics model.

## Inputs and information boundary

The pipeline first revalidates the existing complete Step 27 observations. It
exports restricted input files containing only:

- The declared case and frame rate.
- The two permitted camera calibrations.
- Original frame numbers and timestamps, including per-view timestamps.
- Pixel coordinates grouped by known person and joint correspondences.
- Explicit assistance labels identifying oracle landmarks and correspondence.

The landmarks include projected internal/occluded joint centers. Their person
and joint associations are provided. This is deliberate privileged assistance.
The solver does not detect a person or landmark from RGB or infer visibility.

Root positions, joint rotations, 3D joints, surfaces, contact answers, and intent
labels are excluded. The solver validates an exact input schema, rejects extra
fields, imports no simulator rig or truth modules, and runs as a separate
process with only its input/output paths. This is an explicit API/process
boundary, not an operating-system security sandbox.

The original observations stay on the supervisor/evaluator side. Recovered
joint centers are estimates at an observation boundary; they do not become a
second editable simulator state or uniquely determine axial rotation, detailed
spine posture, or the shoe surface.

## Four controlled cases

| Case | Supplied information | Required behavior |
| --- | --- | --- |
| clean | Original front and diagonal 2D landmarks | Estimate all 9,216 joint positions and satisfy the camera-derived numerical error bound |
| noise_1px | Same inputs with deterministic independent Gaussian noise, standard deviation 1 pixel per coordinate | Estimate positions and report measured 3D error and reprojection residuals |
| single_view | Front view only | Mark depth unobservable; return no unique 3D coordinates |
| duplicated_view | Front calibration and landmarks copied into a second named view | Detect deficient geometric rank; return no unique 3D coordinates |

The duplicated-view case is an artificial negative control, not another camera
that was physically rendered. Noise is applied to the exported 2D coordinates,
not the source state or ground truth. Per-view timestamp mismatches are rejected.

## Mathematics and interpretation

Each orthographic pixel coordinate supplies a linear equation in world X/Y/Z.
Two nonparallel views supply four equations for three unknown coordinates. The
solver operates in pixel units, reports singular values and conditioning, and
uses a relative singular-value cutoff of 1e-8 to decide numerical rank. A single
view or duplicated view has an unconstrained depth direction.

For the clean pair, the evaluator derives a conservative error bound from the
existing 0.001-pixel per-view projection tolerance and the smallest singular
value: sqrt(2) * 0.001 / sigma_min, plus a small floating-point allowance.
The report measures mean, RMS, percentile and maximum 3D error against held-back
simulator truth. Camera conditioning describes the linear geometry; it is not
a learned confidence estimate or a statistical uncertainty model.

## Installation and local run

Save the provided updater as `~/Downloads/dancemotion_step28.py`, then run:

```bash
bash -e <<'SH'
cd ~/Projects/DanceMotion
python3 ~/Downloads/dancemotion_step28.py --apply
python3 src/run_lifting_baseline.py
SH
```

The updater adds five files: two source modules, two regression scripts, and
this guide. It checks the existing Step 27 source interfaces by hash, stages
and tests the additions, and records a checkpoint manifest under
`data/source_backups/step28-<UTC timestamp>/`. It replaces no existing source
and installs no dependency. `--check` performs the staged checks without
installation; `--apply` already includes them. Do not edit concurrently.

The pipeline uses `data/releve_sequence_observations.json` by default and writes
a new `data/lifting_step28/` directory. It refuses an occupied output directory.
To retain an earlier run and make another, use a fresh name, for example:

```bash
python3 src/run_lifting_baseline.py --output-name lifting_step28_run2
```

No new Blender render is needed. Inputs, estimates and reports are separate
from the existing Step 27 outputs. The final completion marker is
`LIFTING_BASELINE_VERIFIED`; the final report is committed only after every
case passes and the source evidence remains unchanged.

Open `data/lifting_step28/overlay.svg` to inspect projected estimates over the
actual front image. It compares the clean and noisy cases at one source time;
the numerical report covers every frame. Return the terminal output together
with `data/lifting_step28/report.json` and `data/lifting_step28/overlay.svg`.

## Acceptance boundary and continuation

The new mathematical and boundary tests are independent of Blender. A local
Step 28 completion result must come from David's existing Step 27 observations;
synthetic test fixtures used during development do not establish that run.

Before delivery, both new regression scripts passed (9 solver tests and 11
pipeline tests). A separate comparison over 3,200 noisy points in 100 varied
camera pairs agreed with NumPy least squares to within 3.92e-13 m; NumPy was
used only in development and is not a project dependency. The existing uploaded
Step 26 static front/diagonal annotations reconstructed 96 positions with
maximum error 4.485e-7 m, within their calibration-derived bound.

The complete four-subprocess path also passed on explicitly hand-built
96-frame fixture observations: 9,216 estimates in each clean/noisy case and
9,216 unobservable results in each missing/duplicate-view case. The overlay was
rasterized and inspected using the supplied front PNG as a test background.
The full fixture's observations and geometry-audit records were synthetic test
inputs; this validation does not substitute for the local Step 28 run below
the actual Step 27 observations.

After this baseline, resume controlled scene variation: first a single
entry/exit or overlap case, then independently held-out motion, appearance,
and camera variations. A future RGB detector can feed this same restricted
observation interface. Train and evaluate it on independent sequences, retaining
the oracle result as a reference and retaining missing observations and failure
cases in the evaluation denominator.
