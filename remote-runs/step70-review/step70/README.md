# DanceMotion Step70 — paired learning-rate continuation

## What this package does

Run two controlled continuations from the actual, unchanged Step69 final checkpoint. Both receive the same twenty original RGB images, all 32 joint targets, the same model and complete Adam state, and 2,000 additional updates. The learning rate is the only between-branch intervention.

| Condition | Starting update | Learning rate | Additional updates | Evaluated update |
|---|---:|---:|---:|---:|
| Original Step69 result | — | 0.001 | — | 2,000 |
| Step70 control | 2,000 | 0.001 | 2,000 | 4,000 |
| Step70 lower rate | 2,000 | 0.0001 | 2,000 | 4,000 |

The fit target remains **mean error ≤2 native pixels and maximum joint error ≤8 native pixels**. A completed experiment may report `fit_goal_met: false`. That is a measured result, not an execution failure. There is no automatic budget extension, checkpoint selection, or promotion of either branch.

This is still an experiment on twenty reused fit images from one related source family. No independent evaluation split is created. Dataset approval and source labels remain unchanged.

## Why this is the next test

The returned Step69 model has mean error **1.618092 px**, maximum error **11.894374 px**, and **23 of 640** joint observations above 8 px. All 23 are wrists, palms, or fingertips. The original failed fit outcome is preserved.

The most useful distinction is between the four fixed cameras and the moving camera. On the 16 fixed-camera images, the learned model's mean error is **1.633453 px**, close to the **1.620711 px** error of an evaluation-only constant mean pose for each camera. On the four moving-camera images, the model achieves **1.556647 px**, compared with **5.430414 px** for that reference. These are descriptive comparisons on the same fit set, not independent baselines learned on a training split.

For synchronous room_NE frames 251→551, one true palm moves about **17.56 px**, while its predicted position moves only **0.35 px**. A low aggregate error therefore does not establish that the network follows pose changes. The Step70 review reports fixed/moving/hand errors, counts above 8 px, and camera-centered pose response alongside aggregate error.

A real CPU readback reproduced the saved GPU predictions within **0.000399 px per joint**. One fixed least-squares solve on the saved 20×128 feature matrix refitted a cloned final affine layer. Actual full-model FP32 inference with that clone reached maximum error **0.016415 px** on these twenty samples. The affine system had condition number about 330,352 and the parameter norm increased 76.48×. This shows fit-set distinguishability in the saved features; it does not establish robust semantic pose features or generalization. The solved layer is a capacity diagnostic only. **Neither Step70 branch starts from it.**

The working hypothesis is that a lower learning rate may allow the existing model to fit the remaining within-camera variation more reliably. The unchanged-rate control measures what another 2,000 updates alone accomplish. Either, both, or neither may reach the frozen fit goal. This one comparison cannot identify an optimal learning rate or establish the cause of Step69's residuals.

## What is included

`reference/` contains the exact issued Step69 package and available actual returned outputs, including the untouched final checkpoint and original RGB images. The uploaded return omitted `midpoint.pt` and `reference_next.pt`; this reference is not a complete backup of the original remote run. See `REFERENCE_PROVENANCE.json`. Step70 does not need those intermediate checkpoints, but they should be archived from llm-60 while available.

`evidence/` contains the return audit, residual analysis, actual CPU inference and capacity measurements, actual CPU update/readback receipts, and explicitly distinguished orchestration/archive/UI checks. The release contains no fabricated Step70 learning result. The small CPU validation checkpoints are temporary test artifacts outside this release; their hashes, readback evidence, and a reproducible three-update check script are included. Every checkpoint produced by the user's full Step70 run will be included in its full return archive.

The runtime needs the same existing Python environment with PyTorch, NumPy, and Pillow. It installs no packages and does not alter that environment. The executable ZIP validates all included file hashes before installation, and uses a new run directory. Existing runs and archives are preserved.

## Commands from codiserver

Assume the downloaded file is `$HOME/Downloads/DanceMotion-Step70-Paired-Learning-Rate.zip`. Adjust that one path if your browser saved it elsewhere.

### 1. Copy the package to llm-60

```bash
scp "$HOME/Downloads/DanceMotion-Step70-Paired-Learning-Rate.zip" llm-60:
mkdir -p "$HOME/Projects/DanceMotion/remote-runs"
```

### 2. Preserve the complete original Step69 run, if it still exists

This uses the new archive utility directly from the uploaded ZIP. It includes every ordinary file in the old run, including the two intermediate checkpoints omitted from its small return. It refuses an occupied archive name. If the source has already been cleared, this rescue cannot recover it; Step70 can still run from the included final checkpoint and inputs.

```bash
ssh llm-60 'python3 -' <<'PY'
from pathlib import Path
import json
import sys

home = Path.home()
sys.path.insert(0, str(home / 'DanceMotion-Step70-Paired-Learning-Rate.zip'))
from archive_run import create_archive
run = home / 'Projects/DanceMotion/runs/step69'
archive = home / 'Projects/DanceMotion/runs/step69_full.zip'
print(json.dumps(create_archive(run, archive), indent=2))
PY

scp 'llm-60:Projects/DanceMotion/runs/step69_full.zip' \
  "$HOME/Projects/DanceMotion/remote-runs/"
```

The archive is outside the original run and the source files stay intact. Keep the SHA256 printed by the utility for comparison after copying. Upload this full Step69 archive as well if available.

### 3. Execute the paired experiment on the GPU

```bash
ssh llm-60 '/home/dflanag3/Projects/character-workshop/ComfyUI/.venv/bin/python -B "$HOME/DanceMotion-Step70-Paired-Learning-Rate.zip" --output "$HOME/Projects/DanceMotion/runs/step70" --device cuda:0'
```

Each condition runs in a fresh process. A third fresh process reloads both final checkpoints, checks predictions and the paired starting-state/runtime invariants, and produces the review. The driver then creates and verifies this **complete** archive automatically:

```text
~/Projects/DanceMotion/runs/step70_full.zip
```

The run directory is `~/Projects/DanceMotion/runs/step70`. The review is `results/index.html`. Fit failures alone still produce `step70_full.zip`. An operational failure instead attempts `step70_failure_full.zip`, retaining partial evidence. An archive cannot be guaranteed after power loss, disk exhaustion, or host deletion; keep the printed source directory if packaging is interrupted.

The final console output includes `STEP70_ARCHIVE_SHA256` and exact copy-back commands. Completion is printed only after successful archive verification. No run files are written after the successful archive snapshot.

### 4. Copy the complete result back before llm-60 is cleared

Run on **codiserver**, after the SSH command returns:

```bash
scp \
  'llm-60:Projects/DanceMotion/runs/step70_full.zip' \
  'llm-60:Projects/DanceMotion/runs/step70/archive_run.py' \
  "$HOME/Projects/DanceMotion/remote-runs/"

python3 -B "$HOME/Projects/DanceMotion/remote-runs/archive_run.py" verify \
  "$HOME/Projects/DanceMotion/remote-runs/step70_full.zip"
```

Expect `FULL_RUN_ARCHIVE_VERIFIED`. Compare its outer archive SHA256 with the value printed on llm-60. This checks the complete inventory, per-file SHA256 hashes, byte sizes, and ZIP integrity. It does not require PyTorch.

If you rescued Step69, verify that received archive too:

```bash
python3 -B "$HOME/Projects/DanceMotion/remote-runs/archive_run.py" verify \
  "$HOME/Projects/DanceMotion/remote-runs/step69_full.zip"
```

For an operational failure, replace `step70_full.zip` in the copy and verification commands with `step70_failure_full.zip`. Preserve the failure archive; it contains the evidence needed for diagnosis.

### 5. Review and return

Extract the complete archive into a new review folder so the HTML retains access to its original images:

```bash
python3 -m zipfile -e \
  "$HOME/Projects/DanceMotion/remote-runs/step70_full.zip" \
  "$HOME/Projects/DanceMotion/remote-runs/step70-review"
```

Open `~/Projects/DanceMotion/remote-runs/step70-review/step70/results/index.html`. Compare baseline, control, and lower rate, especially hands in the fixed cameras. Return **`step70_full.zip`** and your overlay observations. Return the rescued `step69_full.zip` too if available. A screenshot alone does not replace either archive.

## Manual archive command if needed

The driver normally handles this. If a stopped run is intact but no archive was created, run on llm-60 after its processes have stopped:

```bash
python3 -B "$HOME/Projects/DanceMotion/runs/step70/archive_run.py" create \
  --run "$HOME/Projects/DanceMotion/runs/step70" \
  --archive "$HOME/Projects/DanceMotion/runs/step70_manual_full.zip"
```

Then SCP and verify `step70_manual_full.zip` using the same receiving procedure. Do not archive a still-changing run or put the destination ZIP inside the run being archived. The utility refuses symlinks/special files, changed source inventories, corrupt archives, and overwrite of an existing destination.

## Validation performed before this handoff

The assistant installed an isolated CPU PyTorch 2.14.1 build and matched the returned NumPy 2.5.4/Pillow 13.0.0 versions. Actual checks loaded the returned model, performed CPU inference and autograd/Adam updates, and left the source checkpoint unchanged.

For the final Step70 numerical sources, two fresh CPU processes each ran **three actual updates** through the production update loop. A third fresh process reloaded both genuine step2003 checkpoints. Model, Adam, and prediction readbacks matched exactly; both branches began from identical original model/Adam/RNG/data state; CPU updates did not alias the in-memory source checkpoint. These partial checkpoints were explicitly rejected as completed step4000 results. This bounded check is not a full Step70 experiment or a GPU validation.

Separate checks cover full-archive round trips and corruption handling, executable-ZIP orchestration with explicitly non-learning fixtures, strict verifier-gate failures, and all 60 review selector combinations. UI checks use data/JavaScript/DOM-canvas stubs; they do not claim browser pixel rendering. The actual paired 2,000-update GPU results remain to be measured.

For a reproducible CPU component check with this package, using an interpreter that has CPU PyTorch, NumPy and Pillow:

```bash
python -B evidence/cpu/check_continuation.py \
  --package . --output /a/new/outside/cpu-check-directory
```

Do not put this test output inside the sealed package directory. `validation.json` and the evidence receipts describe the precise scope of each check.
