# DanceMotion Step72 — laptop launcher

## Version 2: remote setup source correction

Version 1 failed while Python parsed the remote stage-creation program. A newline
inside a Python program embedded in another Python string became an actual line
break inside a quoted literal. This happened before helper upload, CUDA preflight,
laptop capture, or training. The absence of an unversioned `python` command is
unrelated: startup uses `python3`, and learning uses the explicit ComfyUI venv.

Version 2 keeps all remote setup operations in the ordinary source file
`remote_bootstrap.py`, passing operation arguments separately. The exact source
and serialized shell command are exercised by real local Python/shell processes
using explicitly local SSH/SCP transport surrogates. No user-host connection is
claimed by these tests. The original tests had mocked this setup boundary and
therefore did not catch the syntax defect; their earlier results remain historical
component evidence under `evidence/`.

The complete inner scientific ZIP is preserved byte-for-byte. This repair changes
only launcher setup, its tests, and its documentation/evidence. It installs under a
new manifest-based launcher directory and starts a fresh job. The failed version 1
session is retained; that observed attempt had not started capture or training.
Run this version 2 ZIP again for subsequent reconnects to the new job.

## Run this on your laptop / codiserver

Keep the downloaded ZIP intact and run:

```bash
python3 -B "$HOME/Downloads/DanceMotion-Step72-Laptop-Launcher-v2.zip"
```

The laptop needs Linux, Python 3.10 or later, `ssh`, `scp`, and installed
Blender 5.0.1 on PATH. Your `/usr/bin/blender` is used directly with its normal
system resources. Nothing copies `/usr/bin/5.0`, moves the system installation,
or downloads Blender. SSH uses your existing `llm-60` account/configuration.
Ordinary SSH authentication or host-key prompts may appear.

## Automatic workflow

1. Save one unique job identity, preserving previous runs and recoveries.
2. Check llm-60's existing ComfyUI Python, pinned numerical libraries, a real
   CUDA operation, and available disk space before laptop rendering.
3. Use laptop Blender 5.0.1 to check accelerated EEVEE graphics, render all
   480 selected images, and run all eight original native verifications.
   Laptop capture requires no local PyTorch, NumPy, or Pillow installation.
4. Commit the complete capture with hashes for every file. Create and verify
   a full transfer ZIP, then send it to llm-60.
5. Verify and extract that archive on llm-60. Recheck native capture proofs,
   code, scenes, and the starting checkpoint before learning.
6. Use `~/Projects/character-workshop/ComfyUI/.venv/bin/python` on llm-60 for
   dataset assembly, both 2,000-update training branches, separate checkpoint
   evaluation, review generation, and complete archiving on `cuda:0`.
7. Copy the complete success or failure ZIP back. Compare SHA-256 and size with
   the server receipt, check every payload CRC and SHA-256, and print its path.

Rendering on the laptop is the deliberate change. Blender stays where it is
installed; verified image data crosses to the learning host. All fresh images
share one current renderer. Its identity is recorded, and the existing historical
image drift audit is retained. Historical pixel identity is not assumed.

## Returned ZIP location

A completed experiment is saved under:

```text
~/Projects/DanceMotion/remote-runs/step72_laptop_<UTC timestamp>_<job id>_full.zip
```

A normal capture or learning failure returns `_failure_full.zip`. Failure
evidence is never described as completed training. The final output includes:

```text
STEP72_LOCAL_RESULT COMPLETE
STEP72_LOCAL_ZIP /home/dflanag3/Projects/DanceMotion/remote-runs/step72_laptop_<timestamp>_<id>_full.zip
STEP72_LOCAL_ZIP_BYTES <actual bytes>
STEP72_LOCAL_ZIP_SHA256 <actual SHA-256>
STEP72_LOCAL_ZIP_VERIFIED all_payload_crc_and_sha256_checked=true
```

`STEP72_LOCAL_ZIP` is the exact path to send back. The ZIP includes every regular
file and directory in the scientific run: source recordings, scenes, issued
scientific code/evidence, initial checkpoint, historical/fresh images,
annotations, native/process receipts, dataset, schedule, trained checkpoints
and Adam states, predictions, reports, and review pages. Failure archives retain
partial scientific outputs. Runtime installations are described by receipts.

Live transport logs stay outside the scientific run so they cannot change its
bytes during archiving. The printed launcher directory contains `state/` with
session, preflight, transfer, monitor and return receipts and
`launcher-console.log`. Remote controller logs and receipts stay outside its run.

## Reconnect without repeating training

Keep the laptop awake and this command open for automatic copyback. Remote
training has a detached supervisor and continues through an SSH disconnect.
The laptop monitor retries connection and copyback failures for the same job.

If the terminal closes or the laptop restarts, run the **same ZIP command**.
It reconnects to the saved job or verifies and prints the already returned ZIP;
it does not start another training run. A second invocation during active local
capture is refused. An interrupted capture without its completion receipt is
preserved and not silently repeated.

Keep llm-60 available until local ZIP verification succeeds. A cleared server,
killed supervisor with uncertain surviving workers, or full filesystem is
reported with the saved job paths. Uncertain jobs are never automatically retrained.

## Experiment and validation scope

Step72 remains the four-state versus 64-state coverage comparison: original
Step69 checkpoint and Adam state, image-only CNN, learning rate, 2,000 updates
and 40,000 exposures per branch, 320 fresh training images, 160 fresh reserved
images, and original evaluation definitions. There is no automatic promotion.
This is related-performance transfer within one source family, not real-camera
or independent-family generalization.

The complete inner scientific package adds explicit capture and learning stages
around one shared learning implementation. Original capture, native verifier,
selection, dataset, model, checkpoint, training and evaluation modules and
original graphics/geometric gates remain unchanged.

Tests exercise actual archives, extraction, relocation, saved sessions, detached
controlled child processes, failure/return reporting, transfer integrity and
duplicate-launch prevention. Native and learner operations in tests are explicit
fixtures. Actual laptop graphics and full CUDA training still execute on your
machines; they have not been completed here. Detailed checks are in `evidence/`.
