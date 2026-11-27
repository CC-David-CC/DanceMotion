# DanceMotion Step 69: first image-learning diagnostic

## What this run answers

Can the declared small CNN, initialized from scratch, fit the 32 projected joint locations in twenty existing single-dancer RGB images, and can its actual optimizer state survive a process restart?

This is an intentional overfit diagnostic. Every reported fit image is also an optimization input. There is no validation or test partition, and a successful fit establishes no accuracy on new motion, cameras, crowds, or real footage. The original source family remains `unassigned`; no existing report or dataset approval is modified.

The ZIP contains the complete bounded experiment: original PNGs, original annotation copies, original Step68 Catalog proofs, compact checked targets, code, and release-audit evidence. It needs no DanceMotion checkout, Blender, MuJoCo, camera purchase, model download, or new rendering.

## Run on llm-60

The llm-60 Python executable below was previously verified with CUDA/PyTorch in the user's November 1 setup. This command reuses its installed libraries and writes this experiment to a new DanceMotion run directory. It does not install packages, modify that environment, launch ComfyUI, or stop existing services. The script probes the actual current environment before training.

If the ZIP is currently in `~/Downloads` on codiserver or another Linux machine with the existing SSH alias:

```bash
scp "$HOME/Downloads/DanceMotion-Step69-Image-Overfit.zip" llm-60:
ssh llm-60
```

Then run on llm-60:

```bash
/home/dflanag3/Projects/character-workshop/ComfyUI/.venv/bin/python -B \
  "$HOME/DanceMotion-Step69-Image-Overfit.zip" \
  --output "$HOME/Projects/DanceMotion/runs/step69" \
  --device cuda:0
```

If you downloaded the ZIP directly into `~/Downloads` on llm-60, use that ZIP path instead. Choose a **new** output directory. Existing directories are preserved; rerunning into the same directory is intentionally refused.

The same bundle can run on llm-49 using an already working CUDA/PyTorch interpreter there. This first llm-60 launch is chosen because its interpreter is known, not because the experiment has demonstrated a need for 96 GB. The report records actual memory and throughput. It uses one logical CUDA device; `cuda` is an alias for `cuda:0`. An explicitly requested `--device cpu` is supported, but no GPU failure silently falls back to CPU.

NumPy, Pillow, and PyTorch must be available in the chosen interpreter. This package performs no installation. If the interpreter starts but a dependency or CUDA is unavailable, it writes `learning_step69_failure_return.zip` with the observed reason. Return that evidence instead of changing drivers or rebuilding an existing environment to guess at a fix. If the interpreter path itself no longer exists, return that shell error.

## What happens

1. The executable ZIP verifies CRC, ordinary relative paths, complete file inventory, and SHA-256 hashes. It extracts into the new run directory and uses the exact Python executable that invoked it.
2. The runtime checks its dependency and device availability. It verifies the bound original images, source annotations, identities, labels, and source-family records.
3. A training process performs updates 1 through 1,000. It saves a checkpoint with model parameters, Adam state, random-number state, predictions, code hashes, and input hashes. It then performs one reference update, 1,001.
4. A fresh process loads the checkpoint at 1,000, checks the restored numerical state and predictions, repeats update 1,001, and compares it with the uninterrupted reference. It continues through update 2,000.
5. A third process reloads the final checkpoint, verifies model and optimizer state, reproduces the saved predictions, and computes the final metrics and input-response controls.
6. The driver writes the offline review page, reports, process receipts, and return ZIP.

There are 2,000 updates along the fitted trajectory and one duplicate update for the recovery control: **2,001 actual optimizer updates across the two training workers**. The final checkpoint is the fixed-budget result. No checkpoint is selected by a held-out score, and the script does not extend the budget when a fit target is missed.

The driver preserves partial results on an exception, interruption, or a worker's 90-minute deadline. It terminates only its own child process group. Each child log and process receipt records whether an exit was actually observed.

## Frozen image and label contract

| Property | Value |
|---|---|
| Existing motion cases | `synchronous`, `cross_phase` |
| Synchronous original source frames | 251, 551 |
| Cross-phase original source frames | 412, 551 |
| Views per world state | `room_NE`, `room_NW`, `room_SW`, `room_SE`, `camera_sweep_001` |
| Fit images | 20 original PNGs, 13,214,265 image bytes |
| Source world states | 4 |
| Source episodes / related families | 2 / 1 |
| Native resolution | 1280 × 720 RGB |
| Model resolution | 640 × 360 RGB, full-frame Pillow bilinear resize |
| Joint output | 32 × 2 coordinates; 640 complete joint observations |
| Model | Five convolution layers and two linear layers, 2,026,920 parameters |
| Optimization | FP32, seed 69, full batch 20, Adam, learning rate 0.001 |
| Trajectory budget | 2,000 updates; checkpoint at 1,000 |
| Fit target | Mean native-pixel error ≤ 2 px **and** maximum error ≤ 8 px |

The model receives only the RGB tensor. Camera names, camera calibration, timestamps, actor IDs, world positions, source identities, targets, and surface exposure are outside its `forward()` inputs. There are no pretrained weights, augmentations, target-derived crops, or visibility masks.

Stored targets are continuous image-edge coordinates with origin at the top left; the center of pixel `(i, j)` is `(i + 0.5, j + 0.5)`. A half-size full-frame image scales these coordinates by 0.5. The model predicts **both x and y divided by native image width 1280**, so the mean squared loss preserves isotropic native-pixel error. Evaluation multiplies both axes by 1280 and compares with the original float64 coordinates. Predictions are unconstrained; they are not clipped to the frame or forced through a sigmoid.

The compact target table is rechecked against the exact original annotation values. Episode, world, observation, image, and ancestry bindings are checked against the original Step68 Catalog proofs. The twenty processed RGB arrays have different exact bytes. That removes a direct identical-input/contradictory-target problem in this selection; it does not establish pose identifiability.

## Reading the result

The final report measures native-pixel Euclidean error over all 640 joint observations: mean, median, 95th percentile, maximum, and per-joint, per-image, per-camera, and per-case results. It also records actual runtime, GPU peak allocated/reserved memory, throughput including checks, finite gradient evidence, changed parameters, checkpoint hashes, and numerical recovery differences.

Two label-derived references are included:

| Same-fit-set reference | Mean error | Maximum error |
|---|---:|---:|
| One global mean pose | 24.492639 px | 112.295693 px |
| A separate mean pose for each true camera | 2.382652 px | 31.996302 px |

The second reference uses privileged camera IDs for diagnosis. Those IDs are never CNN inputs. It exposes how much can be explained by camera-specific pose memorization in this tiny set. Neither reference is a held-out baseline.

Batch reversal must reverse the model's predictions. Identical blank RGB inputs must produce the same predictions for every sample. Blank-image and reassigned-prediction errors are reported as same-fit-set controls. These checks do not prove that the network learned anatomical pose features; backgrounds, lighting, cameras, and poses remain correlated.

`IMAGE_OVERFIT_DIAGNOSTIC_COMPLETE` means the declared execution, checkpoint recovery, and readback completed. The separate Boolean `fit_goal_met` says whether the 2 px / 8 px target was reached. A negative result is preserved as a completed diagnostic, with no threshold adjustment.

## Output and return

Within the chosen run directory:

```text
results/run_report.json
results/verification.json
results/index.html
results/final.pt
learning_step69_return.zip
```

Open `results/index.html` to compare model predictions with the original projected targets. Toggle overlays off to inspect original PNGs. The page retains native coordinate scale and reports the error for each selected image.

For a remote browser, run this on llm-60:

```bash
python3 -m http.server 8069 --bind 127.0.0.1 \
  --directory "$HOME/Projects/DanceMotion/runs/step69"
```

From your browser machine, keep a tunnel open:

```bash
ssh -N -L 8069:127.0.0.1:8069 llm-60
```

Then open `http://127.0.0.1:8069/results/index.html`.

Return **`learning_step69_return.zip`** and your overlay observations. If execution stops, return **`learning_step69_failure_return.zip`** or the terminal error if the interpreter never started. The archive includes the final checkpoint when available, actual reports, logs, executed code, and hashes. Original PNGs/annotations and the two intermediate checkpoints remain local and are represented by their exact hashes, sizes, and paths in the return manifest. Keep the run directory; the review page uses its original images.

## Step68 evidence accepted before this release

The returned Step68 archive contained 12 actual mesh snapshots. Ordinary-Python re-evaluation reproduced all 24,840 primitive material-point queries and 1,920 joint-center rays with zero numerical discrepancy. All 384 current-camera subsets and published Catalog records matched; all 60 original PNG bindings were checked. The two native `.blend` files were omitted, so this audit did not reopen them or execute Blender.

All five views together expose 93–98 of 414 sampled primitive addresses per world state. The moving view adds 0–1 addresses beyond the four fixed views. These samples include overlapping primitive components, not a unified outer skin. Those counts are neither body-visible percentages nor joint-visibility labels. Step69 retains all joint targets and uses no exposure mask. Step67/68 user visual observations remain separate from these technical checks.

## Release validation and remaining uncertainty

`validation.json` and `evidence/` identify the source audits, actual-image/target/coordinate checks, metric controls, static model/interface review, and executable ZIP/process/failure tests. Test fixtures are explicitly identified as fixtures.

**PyTorch is unavailable in the assistant's current execution environment. No Torch model, CUDA run, optimizer convergence, or actual numerical checkpoint recovery was executed there.** The model code was statically reviewed; its data path and metrics were checked on the actual PNGs. Your native execution is the first measurement of this optimizer, its fit outcome, memory, throughput, and checkpoint behavior. A positive fit result will still require independent source families before a generalization experiment.

## API references

- PyTorch, saving and loading models and optimizer state: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
- PyTorch, reproducibility and deterministic-algorithm limitations: https://docs.pytorch.org/docs/stable/notes/randomness.html
- PyTorch, official environment/build selector if a later isolated setup is needed: https://pytorch.org/get-started/locally/

The runner uses model/optimizer `state_dict` data and explicit `weights_only=True` loading. Numerical recovery comparisons apply to the recorded software and device. They do not promise identical results across PyTorch releases or hardware.
