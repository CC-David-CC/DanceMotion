# DanceMotion Step71 — completed frozen-checkpoint CPU review

This is a completed CPU evaluation and offline review. **No new GPU job is required.** Open `index.html` after extracting the whole ZIP so its original PNG paths remain intact.

The review contains all sixty original Step67 observations, target coordinates, and actual CPU predictions from three frozen checkpoints: Step69, Step70 control, and Step70 lower rate. It performs no inference in the browser. All metrics were computed before packaging.

## What Step70 established

The visible improvement is supported by the actual returned coordinates, principally in the unchanged-rate control.

| Native GPU result on the twenty fit images | Mean px | Median px | Maximum px | Joint observations above 8 px |
|---|---:|---:|---:|---:|
| Step69 baseline | 1.618092 | 0.658741 | 11.894374 | 23 |
| Step70 control, LR 0.001 | 1.413965 | 0.834378 | 10.430795 | 9 |
| Step70 lower rate, LR 0.0001 | 1.558328 | 0.690056 | 11.840945 | 18 |

Both Step70 branches still miss the frozen maximum 8-pixel target. The original Step69 failure is also preserved. A completed run and a met fit goal remain separate facts.

The control's distal-hand mean decreases from 5.182389 to 3.650957 px, with 103 of 120 hand observations improving. Its moving-camera fit mean/max is 0.820511/2.573911 px. All nine remaining control observations above 8 px are wrists, palms, or fingertips in synchronous fixed-camera views. The worst is the left palm at frame 551 in room_SE.

Improvement is uneven: 280 of 640 total joint observations improve while 360 worsen, and the median rises. Many worsened errors were initially small; the hand improvements reduce the aggregate mean and squared error. The statement “every point is closer” is not supported.

The earlier NE right-palm example now moves 6.148106 predicted pixels between synchronous frames 251 and 551, compared with 0.354833 previously and 17.562857 true pixels. Fixed-camera pose response is beginning to emerge, but the SE view remains weak.

The lower-rate hypothesis did not outperform the matched-budget control. Its sampled optimization was smoother, while the control had transient excursions and still achieved the stronger final mean/max fit. This comparison does not establish an optimal rate or prove the cause of the residuals.

## What the new CPU evaluation measured

All three original checkpoints were loaded unchanged. No optimizer step, output-layer solve, calibration fit, threshold change, checkpoint selection, or dataset promotion occurred.

The input builder checked all original PNG, annotation, Catalog observation, camera, and source-frame associations. The original twenty fit images and labels match their prior byte/coordinate/order bindings. Forty other Step67 observations were evaluated with the same whole-frame RGB resize and original model code.

| CPU result on forty unused observations | Mean px | Maximum px | Joint observations above 8 px, of 1280 |
|---|---:|---:|---:|
| Step69 baseline | 4.896240 | 37.817891 | 267 |
| Step70 control | 4.824244 | 36.638848 | 256 |
| Step70 lower rate | 4.850814 | 39.385828 | 266 |

The control's mean error improves about 1.47% on these unused observations, compared with 12.62% on the fit images. Transfer is limited in this diagnostic. On the control's unused moving-camera views, mean/max error is 11.532659/36.638848 px; on its unused fixed-camera views it is 3.147140/22.423303 px.

There is no new unused-frame pass/fail gate. These are diagnostic measurements on unused frames from the same related source family, not an independent benchmark. The input set and source approval status remain unassigned/unchanged.

### Duplicate and lineage limitations

There are 60 original PNG byte streams but 55 unique decoded/resized RGB images. The two cases' five frame 1 camera views have identical pixels and targets. All these duplicates are within the unused group; no unused RGB image duplicates a fit image.

The main unused diagnostic retains all 40 observations. A separate sensitivity summary reports 35 unique RGB/target representatives. It gives the control mean/max 4.966956/36.638848 px and the same limited-transfer interpretation. The review still displays all 60 source identities.

Twelve recorded case/frame identities contain eleven distinct numerical 3D joint arrays. Frame 1401 also returns close to the initial pose, approximately 1.3 mm away at most. The common rig, environment, motion ancestry, and repeated/related poses make these observations dependent. This package does not create a train/test split.

### CPU readback qualification

CPU PyTorch 2.14.1, NumPy 2.5.4, and Pillow 13.0.0 evaluated the actual checkpoint tensors. Model and Adam loading matched the saved numerical values exactly, and their states stayed unchanged during inference. All original files stayed unchanged.

The maximum per-joint difference between CPU fit inference and the saved CUDA fit predictions is below 0.00054 px across the three checkpoints. The original CPU loader's FP32 division by 255 has one-ULP-scale differences from the recorded GPU normalization, despite identical uint8 RGB. This is recorded explicitly. The same original CPU preprocessing is used for every model and both frame groups. The original same-device CUDA verifier was neither changed nor presented as replayed on CPU.

## What to inspect

The review defaults to the control on unused frames. Its selectors allow every combination of existing case, camera, frame, and checkpoint; the fit/unused/all filter retains the actual source identities.

Useful starting points:

1. **Fit / synchronous / room_SE / frame 551 / left_palm:** the largest remaining fit error.
2. **Fit / synchronous / room_NE / frames 251 and 551 / right_palm:** improved pose response that still underestimates motion.
3. **Unused / synchronous / camera_sweep_001 / frame 1401 / left_fingertip:** the control's largest unused-frame error.
4. Switch to fixed cameras at the same unused frame to compare viewpoint-dependent behavior.

Hide target/prediction/skeleton overlays to inspect the original PNG. The magnifier uses native source pixels with nearest-neighbor display scaling. It does not enhance the image or move recorded coordinates. Per-image and comparison metrics are read from the saved CPU report rather than recomputed in JavaScript.

## Open the review on codiserver

Assuming the downloaded file is in `~/Downloads`, extract it into a new folder:

```bash
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step71-CPU-Review.zip" \
  "$HOME/Projects/DanceMotion/reviews/step71"
```

Open `~/Projects/DanceMotion/reviews/step71/index.html` in your browser. No SSH, SCP, model installation, or training is needed for this review.

Your returned Step70 archive passed full inventory/hash verification: 117 issued files and 22 generated run files, including all three required model checkpoints, were present. Keep that full archive as the source of the model states.

## Package contents

- `index.html`: offline interactive review of actual CPU predictions.
- `images/`: all 60 original native PNGs, copied byte for byte.
- `dataset.json`: the canonical review identities, image paths, native targets, joint order and skeleton.
- `predictions.json`: actual CPU outputs for all three checkpoints and all 60 observations.
- `report.json`: full metrics, runtime, checkpoint readback differences and frozen-state checks.
- `input_provenance.json`: original source/annotation bindings, duplicate groups and motion lineage.
- `evidence/`: independent Step70 return/coordinate audits, independent Step71 evaluation checks, CPU arithmetic evidence and review validation receipts.
- `dm71_dataset.py`, `dm71_evaluate.py`, `dm71_review.py`: the source used for this diagnostic and review.
- `SHA256SUMS.json`: hashes of the packaged files, excluding the hash manifest itself.

The review ZIP contains the completed numerical results and original images. It does not duplicate the three checkpoints already preserved in `step70_full.zip`.

## Optional reproduction

This computation has already been performed here; this command documents reproduction, not an additional task for the user. Use the recorded CPU dependencies and an extracted, unchanged Step70 full run plus the original Step67 archive:

```bash
python -B dm71_evaluate.py \
  --step70-run /path/to/extracted/step70 \
  --step67-archive /path/to/motion_step67_return.zip \
  --output /a/new/evaluation-directory
```

The evaluator pins the issued source manifest and all three actual checkpoint hashes. It writes to a new directory outside the source run and verifies source/numerical state preservation. It has no optimizer-update or device-selection option. Source runtime differences are reported; no exact CPU-versus-GPU trajectory equivalence is assumed.
