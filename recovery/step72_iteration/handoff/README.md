# DanceMotion Step72 — experiment with a verified capture handoff

This inner package is driven by `DanceMotion-Step72-Laptop-Launcher.zip`.
Run that outer ZIP on codiserver / the Linux laptop. It uses installed Blender
5.0.1 locally, transfers the complete verified capture, runs learning and
evaluation on llm-60, and returns the verified full ZIP automatically.

## Revision 3: explicit capture and learning stages

The earlier offline recovery assumed Blender was a portable folder. The actual
system installation spans `/usr/bin/blender` and `/usr/lib/blender`, with system
Python. Its nominal LOCAL path `/usr/bin/5.0` does not establish a directory
that exists or a relocatable distribution.

This revision places the boundary after completed native observations. The
capture host keeps its application. The learning host consumes exact verified
image, annotation and proof bytes. The actual renderer and both hosts are
recorded; no Blender or graphics runtime is required on the learning host.

The launcher calls these stages on their respective hosts:

```bash
python3 -B RUN_ROOT/run.py --stage capture --device cuda:0 --blender /usr/bin/blender
COMFYUI_PYTHON -B RUN_ROOT/run.py --stage learn --device cuda:0
```

For capture, `device` declares the intended learning device. The unchanged native
probe checks actual accelerated graphics. Capture requires standard-library
outer orchestration plus Blender's interpreter, with no local numerical packages.
After 480 renders and eight native verifications, `results/capture_ready.json`
commits every file in the run. The full transfer archive binds that receipt.

Before learning, the receiver rejects added, missing or changed capture files,
rechecks native proofs and process receipts, and retains original laptop paths
as historical metadata. It then performs the original dataset assembly, checkpoint
restore, schedule, both workers, separate evaluation, review and full archive.
One shared learning implementation serves staged and combined execution. Existing
learning outputs prevent another execution.

Live transport logs stay outside the scientific run. The scientific archive
contains every regular file and directory in the run, including capture and
learning host receipts, original Blender/graphics evidence, and capture commit
SHA-256. External runtime installations are described by receipts.

Revision 2's fix is retained: the create-only graphics probe owns the new
`results/runtime/render_probe` directory. Earlier component evidence is retained
with its original scope. Revision 3 tests use explicit native/learner fixtures
to check the new stage boundary; they do not claim actual laptop rendering or
GPU training. Those operations still execute on the user hosts.

## What this experiment changes

| Property | Narrow practice | Broader practice |
|---|---:|---:|
| Selected training body-state records | 4 | 64 |
| Training images, five views per state | 20 | 320 |
| States from each training recording per batch | 2 | 2 |
| Images per optimizer update | 20 | 20 |
| Additional optimizer updates | 2,000 | 2,000 |
| Training image exposures | 40,000 | 40,000 |
| Learning rate | 0.001 | 0.001 |
| Starting model and complete Adam state | Actual Step69 final | Same actual Step69 final |

The source checkpoint starts at update 2000; each final checkpoint is update 4000.
The original source checkpoint SHA256 is:

```text
0ecf0369e3bc306a5c9af042c2695319490050633d4c70a72c1886e308ba1b76
```

The narrow run repeats the four original fitted world states. The broader run
cycles through 32 sampled states from each of the two Step66 recordings. In each
of 125 passes, it visits each selected state once, in a deterministic shuffled
order, with all five cameras together. The complete 2,000-batch schedule is frozen
before either run updates a weight.

Both conditions use the **same fresh image files** for their shared four states.
The original 20 PNGs are also retained and measured separately. This keeps the
main comparison within one current image producer while exposing any renderer
drift from the earlier run. It is a fresh-render narrow control, not a claim of
byte-identical replay of the Step70 GPU run.

No architecture change, extra optimizer steps, different learning rate,
target-guided crop, augmentation, visibility mask, or model selection is added.
The model still receives the resized whole RGB image only. Names, cameras, frame
numbers, timestamps and simulator coordinates are used for supervision and
evaluation, never passed into the image model.

## Sampling and reserved performances

The existing recordings contain 1,401 saved states each. The sampler extends the
established root-relative joint-distance rule to a larger required-anchor set. It
starts with all six previous atlas anchors in each training recording, then adds
the original frame whose pose is furthest from its nearest selected pose. All
frames retain their actual stored timestamps and poses. Exact distance ties use
the earliest frame. The procedure never consults model predictions or errors.

The selected lists are in `selection.json`; their source bindings and full
geometry-only audit are in `evidence/coverage_selection.json`. The exact sampler
can be rerun with the standard library:

```bash
python3 -B dm72_selection.py --project project --verify selection.json
```

The complete Step50 left and right performances are excluded from both training
conditions. Sixteen states from each, at or after three seconds, supply the
160-image reserved evaluation. All samples remain in the primary score, including
near-neutral poses. Continuous distance to the selected training poses and
geometry-only near-neutral/overlap flags provide secondary views of the result.

These recordings share the same controller and source family. This is a test of
**transfer between related performances**, not an independent-family test. The
source catalogs keep their inherited `unassigned` split. Once we inspect these
results, they become development evidence for later choices.

Both training recordings start in an identical state, and both contain near-rest
anchors. The 320 training rows are image records, not an assertion of 320 unique
images. The dataset audit measures exact decoded RGB groups and pose overlap.
No duplicates are silently removed or assigned a new source-family identity.

## Cameras, scene and geometry boundary

There is one dancer at constant scene placement `[0, 0]` in all four performances.
The four fixed cameras retain the accepted calibration. The fifth camera follows
the same prescribed sweep from `[-2, -4.5, 1.3]` to `[2, -4.5, 1.3]` metres,
looking at `[0, 0, 1]`, over the original 14-second recording.

Denser times expose both more poses and more positions along that moving path.
Fixed-view and moving-view scores are therefore reported separately. Camera-pose
estimation is not part of this experiment.

All four full native scenes were built, saved, reopened and checked locally using
Blender 5.0.1. The original capture code then loads those immutable scenes without
rebaking animation or stepping physics. Native images remain 1280 × 720, with the
accepted EEVEE settings. The learning input remains a 640 × 360 bilinear resize.

The native geometric verifier runs in a **fresh Blender process** using the same
Python arithmetic as the image producer. Its original code and tolerances are
unchanged. An observed cross-version Python `sum()` difference at about
1.8×10⁻¹⁵ in derived camera translations made a previous exact JSON comparison
fail. Keeping exact camera calculations within the native runtime resolves that
boundary without rounding labels or relaxing checks. The learning process checks
the bound files and associations and consumes the native verified labels.

## Evaluation and review

The workers record training-only progress. Reserved predictions are produced only
after both final checkpoints and their actual optimizer counters have passed the
separate verifier. It evaluates the source checkpoint and both final models on
the same observations.

The primary score is the equally weighted mean of the two reserved performances’
native-pixel joint errors. Each performance has the same sample and view count.
The report also includes p95, maximum, fixed/moving views, wrists/palms/fingertips,
each image, each joint and each camera, original training anchors, all broader
practice images, historical images, and geometry-only overlap strata.

There is no early stopping, best-checkpoint search, automatic budget extension,
significance claim or automatic promotion. The original Step69 and Step70 fit
failures remain in the evidence. Successful execution can still produce a result
in which broader practice is worse; that remains a valid outcome to inspect.

After extracting the complete return ZIP, open:

```text
step72/results/index.html
```

The page is self-contained apart from the original PNGs beside it in the run
tree. Filters select observations; they do not change coordinates. Pink marks the
projected targets, cyan the selected model’s prediction. The native-pixel
magnifier is a review aid only, never a model input crop.

Expected successful completion lines include:

```text
STEP72_FIVE_CAMERA_COVERAGE_CAPTURE_VERIFIED
STEP72_DATASET_AND_SCHEDULE_FROZEN batches_per_branch=2000 exposures_per_branch=40000
STEP72_BRANCH_COMPLETE narrow
STEP72_BRANCH_COMPLETE broad
STEP72_FINAL_COMPARISON_VERIFIED
STEP72_FULL_ARCHIVE_CREATED .../step72_full.zip
STEP72_COVERAGE_COMPARISON_COMPLETE
STEP72_REVIEW .../step72/results/index.html
```

`validation.json` separates inherited component evidence from the staged-driver
checks. Full image capture remains pending on the laptop; paired learning and
evaluation remain pending on llm-60.
The full experiment is not claimed complete merely because this package passes
its release checks.

## Scope

This small CNN remains a learning diagnostic. The inherited motion is a bounded,
fixed-stance mechanical mannequin repertoire. Geometric labels include hidden
joint centers; they are not assertions that each joint is visually observable.
The experiment does not establish learned identity association, temporal
tracking, multi-camera fusion, ten-person pose accuracy or transfer to real
camera footage. It gives us a measured answer about whether broader practice is
the next useful intervention before changing those other parts of the system.
