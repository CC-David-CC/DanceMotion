# DanceMotion Step 50 — one support-aware controller for the whole body

## Starting checkpoint

Step49 revision 2 completed the original bend at 1,000 and 2,000 Hz. The user
visually accepted the smooth bend–hold–rise with both feet staying planted.
The earlier upper-body phrases passed under the preceding posture controller;
that is not evidence that they already pass under the support-aware controller.

This experiment checks that transfer, then combines the same upper-body targets
with the same shallow bend. One controller produces all internal motor commands.
No old upper-body servo is mixed with a new leg controller. No physical recording
is spliced, mirrored to manufacture a second result, retimed, or corrected.

## Run on codiserver

Save `DanceMotion-Step50-Whole-Body-Coordination.zip` in `~/Downloads/`:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step50-Whole-Body-Coordination.zip"
test ! -L tools
mkdir tools/mujoco_step50

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step50-Whole-Body-Coordination.zip" \
  tools/mujoco_step50

bash tools/mujoco_step50/run.sh \
  2>&1 | tee data/mujoco_step50_setup.log
SH
```

Use the existing `tools/mujoco_step34/.venv/bin/python` with MuJoCo 3.14.0 and
NumPy. No dependency installation, network access, GPU work, Blender export,
rendering, or training occurs. The wrapper sets BLAS/OpenMP worker limits only
for its subprocesses. Tool/output names must be unused. Do not delete results,
rerun historical installers, or edit sources concurrently to bypass a guard.

Keep `data/mujoco_step49_r2/`, including its two successful dense bend recordings.
They are required locally for exact baseline comparisons. No additional upload
is needed before this run.

## Fixed ten-trial plan

| Group | Reference | Rates | Duration per run |
|---|---|---|---|
| Regression | Accepted support-aware bend | 1,000 and 2,000 Hz | 12 s |
| Controller transfer | Original left-leading arms and torso | 1,000 and 2,000 Hz | 14 s |
| Controller transfer | Original mirrored right-leading arms and torso | 1,000 and 2,000 Hz | 14 s |
| Whole body | Left-leading upper phrase plus bend | 1,000 and 2,000 Hz | 14 s |
| Whole body | Mirrored right-leading upper phrase plus bend | 1,000 and 2,000 Hz | 14 s |

The maximum integration budget is **204,000 physics steps**, not a search or a
wall-clock estimate. Both bend regressions must reproduce before the transfer
and combined trials begin. A behavioral failure in a new trial is retained;
the remaining declared trials still run unless execution integrity fails.
All ten trials must pass for the overall result to pass.

The regression comparison checks every original native state: qpos, qvel,
commands, actuator forces, COM and velocity, floor reaction, and original time.
The canonical recording digest and complete movement verdict must also match.
It does not repeat the old-controller falls from Step47.

## Composition is target data, not an additional controller

The upper phrase is exactly the prior 14-second named-joint timeline: each elbow
bends 30 degrees and each shoulder lifts 20 degrees; the second arm starts two
seconds later; lumbar and thoracic turns each reach ±5 degrees. The right-leading
phrase swaps the arm order and reverses the torso-turn order.

The lower phrase retains its original timing and amplitudes:

* 0–1 s: neutral and initial settling.
* 1–4 s: hips/ankles reach 15 degrees and knees reach 30 degrees.
* 4–6 s: shallow bent hold.
* 6–9 s: rise.
* 9–12 s: neutral lower-body recovery.

For the combined 14-second timeline, the legs simply remain neutral for two more
seconds. No existing knot, active interval, signed hold, or speed is changed.
The final whole-body recovery is measured at **13–14 s**. The original 12-second
regression still measures its final recovery at **11–12 s**.

The upper and lower tracks name disjoint joints. Existing composition rejects
two writers for one joint. The same BoundTimeline evaluates the resulting twelve
commanded joints. Unlisted joints retain their original local targets.

Desired root placement still derives one translation from eight reference foot
anchors. It is geometry of the intended pose, NOT a command imposed on the free
physical root. Only internal motor commands are written. MuJoCo determines the
actual contacts, pelvis movement, sway, and any failure. No root force, welded
foot, velocity reset, floor snapping, pose replacement, or automatic retuning.

## One declared timeline clock, not a twelve-second controller assumption

Three small shared updates remove the previous experiment's fixed-duration
assumption, with exact backups:

```text
tools/mujoco_step49_r2/balance_policy.py
tools/mujoco_step48/support_probe.py
tools/mujoco_step46/lower_metrics.py
```

The policy passes the actual command time to its reference-derivative routine
instead of clamping that time at twelve seconds. The existing derivative routine
reads the reference's declared duration for validity and endpoint extension.
The existing lower-body measurement selects the final recovery window from the
same timeline, rather than always using 11–12 seconds.

The original twelve-second numerical behavior is a regression requirement.
The solver, objective, gains/weights, bound checks, KKT tolerance, actuator
conversion, contact law, physical model, runner, recorder, replay, and original
test files are unchanged. The new experiment uses the accepted low-level loader;
it does not invoke old study-selection entrypoints against intentionally newer
source versions. Historical source receipts and package manifests remain history,
not rewritten to claim different code was previously executed.

Step46 had already added `root_placement` metadata to BoundTimeline. When checking
the older Step45 descriptor, Step50 explicitly verifies all its original fields
and requires the newer upper-only anchor declaration to be empty. This is only
a historical-metadata comparison; it is not an alternate target-evaluation path.

The installer checks the accepted checkpoint, stages the three updates in a
private dependency copy, and runs the new tests there before touching installed
sources. Exact backups and a migration receipt go under:

```text
data/source_backups/step50-reference-clock-<UTC>/
data/step50_clock_installation.json
```

Publication is guarded per file with best-effort rollback, not a multi-file
filesystem transaction or a lock against concurrent editors. A partial migration
or unexpected user edit causes a stop. Repeat installation validates the existing
receipt/backup instead of making another backup. It does not rerun prior installers.

## Scoring and physical evidence

Every trial uses the same existing integration/recording loop and full-horizon
fall observer. Both desired and actual states are retained separately. Both
mirrored physical trials start independently; their recordings are never created
by reflecting one successful trajectory.

The unchanged named-joint scorer evaluates each commanded and neutral joint,
every signed hold, every phase, full-trajectory error, tilt, height, support,
foot drift, torque saturation, joint limits, penetration, and final rest. Torso
orientation is measured relative to the pelvis, not inferred from world turning.
A pelvis-only swivel cannot substitute for spinal articulation.

Bend and whole-body trials additionally use the existing lower-body observations:
relative leg-height descent/return, per-phase leg-height tracking, material sole
landmark heights, and foot orientations. An upper-only transfer does not receive
a false requirement to bend its knees. This distinction follows the commanded
motion, not a special exception to conceal a failed result.

All physical thresholds remain unchanged, including 5-degree per-joint/per-phase
RMS tracking, 15-degree worst joint error, 10-degree pelvis tilt, 5 mm contact
penetration, and the earlier lower-body foot/height limits. The complete numeric
profile is written to plan.json before native trials.

Any fall remains a failed movement even if the body later becomes quiet. The
fixed horizon continues after a fall unless nonfinite data, engine warnings,
optimizer rejection, source conflict, state mutation, incorrect motor output, or
unexpected external support stops execution. Rejected numerical problems retain
NPZ/JSON sidecars when available; no rejected command is applied and no solver
fallback or easier profile is selected.

## Expected progress

```text
STEP50_PREFLIGHT_AND_REFERENCE_CLOCK
STEP50_CONTRACT_TESTS_PASS
STEP50_PREFLIGHT_PASS
STEP50_REFERENCE_CLOCK_INSTALLED
STEP50_INSTALLED_COLD_BINDING
STEP50_NATIVE_WHOLE_BODY_COMPARISON
STEP50_BIND_ACCEPTED_SUPPORT_AWARE_BEND
CAPTURED_QP_REPAIR_VERIFIED ...
STEP50_WHOLE_BODY_TARGET_GEOMETRY_VERIFIED
BALANCE_POLICY_NATIVE_CONTROLS_VERIFIED simulation_steps=0
STEP50_RUN bend_regression_1000hz ...
STEP50_ACCEPTED_BEND_REPRODUCED ...
STEP50_RUN bend_regression_2000hz ...
STEP50_ACCEPTED_BEND_REPRODUCED ...
STEP50_RUN upper_left_1000hz ...
...
STEP50_RUN whole_left_1000hz ...
...
WHOLE_BODY_COORDINATION_EXPERIMENT_COMPLETE
```

Inherited STEP36/STEP47 progress markers come from the reused runner/observer.
A marker containing `FAILED_PREFIX_REPRODUCED` is the older observer's name for
its comparison operation; here it compares the successful Step49r2 bend.
Preflight reports elapsed execution periodically; no success is implied until
its completion marker.

The final result is:

```text
BOUNDED_WHOLE_BODY_COORDINATION_ESTABLISHED
```

or:

```text
WHOLE_BODY_COORDINATION_NOT_ESTABLISHED
```

Both completed outcomes retain replayable trials. An execution-integrity stop
instead prints STEP50_STOP. Do not replay before experiment completion.

## Replay the two whole-body recordings

After `WHOLE_BODY_COORDINATION_EXPERIMENT_COMPLETE`:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
for trial in whole_left_1000hz whole_right_1000hz; do
  printf '\n=== Whole-body trial: %s ===\n' "$trial"
  tools/mujoco_step34/.venv/bin/python \
    tools/mujoco_step36/replay.py \
    --output-name mujoco_step50 \
    --trial "$trial" --speed 0.5
done
SH
```

Close the first window to open the second. Look for the actual leg bend/rise,
independent arm timing, chest turns relative to the pelvis, and both feet staying
near the floor. A viewer loop restart is not a physical reset inside the trial.
Left/right are canonical body labels, not screen sides.

## Outputs and return packet

```text
data/mujoco_step50/report.json
data/mujoco_step50/plan.json
data/mujoco_step50/target_geometry.json
data/mujoco_step50/*_canonical.jsonl.gz
data/mujoco_step50/*_observations.jsonl.gz
data/mujoco_step50/*_controller.jsonl.gz
data/mujoco_step50_return.zip
```

All dense actual/target, contact, and controller streams remain locally intact.
To avoid uploading ten full high-rate diagnostic streams, the return packet
contains the complete reports, complete **100 Hz canonical recordings**, and
explicit **100 Hz subsets of diagnostic/controller rows**. Original indices and
timestamps are preserved. `review_manifest.json` records source hashes, original
counts, sampling stride, selected counts, and hashes of the returned files.
These subsets do not establish dense extrema or every optimizer solve; full-rate
scores remain the evidence of the local evaluator unless their dense inputs are
separately reviewed. No measurement or native acceptance gate is downsampled.

Return `data/mujoco_step50_return.zip`, terminal output, and your replay observation.
On a stop return `data/mujoco_step50_setup.log` and `failure.json` when present,
plus `optimizer_failure.json` and `rejected_problem.npz` for a numerical rejection.
Preserve partial outputs and backups. An error before output creation cannot
write its failure sidecar.

## Validation boundary

The external validation record lists tests actually executed in the assistant
workspace. Constructed trajectories, artificial-engine checks, source equality,
and cold-start/installer checks are not native whole-body motion evidence.
The pinned MuJoCo 3.14.0 wheel could not be retrieved in this workspace; these new
native simulations and GUI playback must be qualified on codiserver.

The prior impact-penetration defect is not fixed here. This is one engineering
mannequin with two declared fixed-stance schedules, not a validated human body,
general balance, walking, contact transitions, disturbance recovery, training-ready
dataset, or automatic controller deployment.

Primary inherited API references (no new integration/optimization API introduced):
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
