# DanceMotion Step 45 — combine torso turns and staggered arms

## Accepted starting point and question

Step 44 passed its two fourteen-second isolated torso trials and the operator
accepted the replay. Step 43 previously passed the continuous staggered arm
schedule. This experiment asks whether the same controller can execute those
**joint targets together**. Success of each component does not imply success of
the combination. No combined physical outcome is assumed in advance.

## Run on codiserver

Save `DanceMotion-Step45-Upper-Body-Coordination.zip` to `~/Downloads/`:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
test -f "$HOME/Downloads/DanceMotion-Step45-Upper-Body-Coordination.zip"
test ! -L tools
mkdir tools/mujoco_step45
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step45-Upper-Body-Coordination.zip" \
  tools/mujoco_step45
bash tools/mujoco_step45/run.sh \
  2>&1 | tee data/mujoco_step45_setup.log
SH
```

The tool/output names must be unused. The existing
`tools/mujoco_step34/.venv/bin/python` and MuJoCo 3.14.0 are used. No dependency
installation, network, GPU allocation, rendering, animation baking or training.
Preserve previous outputs. Do not rerun older installers after this update.

## Fixed experiment

Six trials, each one continuous fourteen-second simulation:

| Trial | Target | Rate |
|---|---|---:|
| arms_reference_1000hz | Accepted Step43 left-leading arms, no torso track | 1,000 Hz |
| torso_reference_1000hz | Accepted Step44 signed torso turns, neutral arms | 1,000 Hz |
| left_lead_turn_1000hz | Left-leading arms + left-then-right torso turns | 1,000 Hz |
| left_lead_turn_2000hz | Same combined target | 2,000 Hz |
| right_lead_turn_1000hz | Right-leading arms + right-then-left torso turns | 1,000 Hz |
| right_lead_turn_2000hz | Same mirrored combined target | 2,000 Hz |

Maximum integration steps: **112,000**. Each completed trial has 1,401 saved
canonical states at 100 Hz. Both component baselines must reproduce the original
accepted trajectories before any combined trial starts. Their complete clocks,
all sampled world positions/orientations, common tracking metrics, final COM and
minimum self-gap are checked. The torso baseline also compares its relative
orientation RMS measurements. Existing reproduction budgets are unchanged:
0.1 mm position/COM, 0.001 degree orientation/shared tracking error and 0.05 mm gap.

Only references are combined. Previously recorded physical trajectories are
**not** added, blended, spliced, mirrored into another result or replayed as
physical state. Each arm retains its 20-degree shoulder and 30-degree elbow
curve. The second arm starts two seconds later. Lumbar and thoracic retain
5-degree turns in each direction, for a nominal +/-10-degree chest turn.

| Global time | Left-leading combined target |
|---|---|
| 0–1 s | All targets neutral; initial settling |
| 1–3 s | Left elbow bends while torso turns left |
| 3–4 s | Left shoulder starts rising; right elbow bends; torso holds left |
| 4–6 s | Arm phases continue while torso returns to center |
| 6–7 s | Left shoulder lowers; right shoulder rises; torso pauses centered |
| 7–8 s | Left shoulder continues lowering; right arm holds raised; torso turns right |
| 8–10 s | Left elbow straightens; right shoulder lowers; torso finishes/holds right |
| 10–12 s | Right elbow straightens while torso returns to center |
| 12–14 s | All joint targets neutral; recovery |

The right-leading target swaps arm timing and reverses torso signs. This makes
it a genuine geometric mirror of the reference. It is simulated independently;
reflection of the actual recordings is only a diagnostic comparison.

Angles refer to our prototype's parent-relative joint frames, not measured human
anatomical angles. The root is not actuated. Lower-body targets remain neutral,
not world-space locks. Feet, legs and pelvis can respond physically. Initial
floor alignment is performed once as in prior experiments; there are no live
pose/velocity resets, welded feet, injected supports or forced counterbalance.

## One representation and one narrowly scoped shared correction

The accepted `joint_timeline.py` already supports simultaneous tracks for named
joints. This package composes **disjoint track dictionaries on the same clock**:
one writer per joint; duplicate joint ownership or incompatible duration fails.
No new target format, integrator, controller or blending representation is added.
All physical execution still calls the existing `experiment.run_trial` once per
trial. The same accepted model bytes, masses, ranges, 609 self-contact pairs,
57 attachment exclusions, 5 ms self-contact response, floor law, gains and torque
limits are retained.

The old relative-observation helper required the timeline to contain *only*
lumbar and thoracic tracks. That confuses an observation's dependency with
exclusive ownership of the entire reference. Arms do not alter chest orientation
relative to pelvis. The helper now requires **both spine tracks to be present**,
while retaining its matching spine-window and target-derived measurement checks.

The only backed-up replacement is:

```text
tools/mujoco_step44/timeline_metrics.py
```

Its change is one precondition and its explanatory sentence. No score, tolerance,
force limit, controller or existing test is altered. The update runs the original
Step44 reference suite on the still-unchanged installation, then the unchanged
Step44 metric suite and the new combined suite against the staged candidate.
`measurement_manifest.json` records the exact before/after source hashes and
accepted Step44 report hash. Historical manifests/reports remain unchanged; they
are not claimed to describe newer bytes.

The installer rechecks inputs before writing, creates an exact source backup,
and publishes the single replacement using the existing Step43 publication
helper. It preserves later user edits during best-effort rollback. This is not
a filesystem lock; do not edit or run concurrent writers. Repeat installation
checks the installed hashes/receipt and does not create another backup.

## Measurement and outcome

Six commanded joints must execute their signed holds, track through their own
active windows, and return. Every controlled internal joint, including the
uncommanded neck, wrists and lower body, is scored in each phase formed from the
**union of all track knots** after initial 0.5-second settling.

Chest orientation is measured **relative to pelvis** throughout the entire
combined reference. A whole-body swivel cannot substitute for spinal motion.
The actual/target relative quaternion difference, signed heading on both turn
plateaus, every relative-orientation phase and final recovery must pass.
Pelvis-world yaw and foot-heading changes remain diagnostics, not artificial locks.

Inherited criteria are unchanged: 5-degree per-joint/phase RMS, 15-degree worst
joint error, 10-degree root tilt, 0.1 m height loss, 1-degree soft joint-limit
excursion, 5 mm floor/self-contact penetration, 20 mm foot-landmark drift,
feet-only support, continuous floor contact after settling, and bounded saturation
and final COM motion/support force. The 5 mm engineering contact budget is not
an anatomical or production image-label precision guarantee.

The same contact observer measures every native integration state. Independent
capsule checks cover the recorded 100 Hz states. Complete desired/actual dense
traces and actual canonical states remain separate. Final good posture cannot
hide a failed intermediate phase.

Both lead/turn directions at both timesteps must pass. Falls/behavioral failures
remain recorded and later planned trials continue unless execution integrity
fails. No retuning, amplitude reduction, trial deletion or automatic promotion.
Mirror and timestep comparisons are diagnostics, not convergence proofs.

## Progress and replay

```text
STEP45_PREFLIGHT_PASS
STEP45_RELATIVE_OBSERVATION_INSTALLED
STEP45_BIND_ACCEPTED_TORSO_CHECKPOINT
STEP45_MODEL_BOUND ...
TORSO_RELATIVE_ORIENTATION_NATIVE_VERIFIED
STEP45_COMBINED_TARGET_GEOMETRY_VERIFIED
STEP45_COMPONENT_REPRODUCED arms_reference_1000hz
STEP45_COMPONENT_REPRODUCED torso_reference_1000hz
STEP45_RUN left_lead_turn_1000hz ...
...
UPPER_BODY_COORDINATION_EXPERIMENT_COMPLETE
```

Inherited `STEP36_TRIAL` and `STEP36_PROGRESS` messages are expected. The final
outcome is `BOUNDED_UPPER_BODY_COORDINATION_ESTABLISHED` or
`UPPER_BODY_COORDINATION_NOT_ESTABLISHED`. Both completed experiments are
replayable. The latter is not an execution error and must not be concealed.

After the completion marker, run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
for trial in left_lead_turn_1000hz right_lead_turn_1000hz; do
  printf '\n=== Combined torso and arms: %s ===\n' "$trial"
  tools/mujoco_step34/.venv/bin/python \
    tools/mujoco_step36/replay.py \
    --output-name mujoco_step45 --trial "$trial" --speed 0.5
done
SH
```

Close the first viewer to advance. Observe independent arm timing, chest turning
relative to pelvis, overlap transitions, feet and sway. The loop restart is
playback, not an event in the physical run. Viewer per-trial status remains
`BOUNDED_JOINT_MOTION_ESTABLISHED` (or failure), because it uses the generic scorer.

## Evidence to return and recovery

Send terminal output, `data/mujoco_step45/report.json`,
`data/mujoco_step45/target_geometry.json`, and your replay observation. The report
includes component comparisons and the repeated native relative-orientation probe.
Keep dense trajectories locally. No additional upload is needed before running.

On `STEP45_STOP` or an installation failure, keep the partial directory and send
`data/mujoco_step45_setup.log` plus `data/mujoco_step45/failure.json` when present.
An error before the output directory exists cannot produce that failure file.
A failed baseline aborts before new combined trials. Do not delete old recordings
or rerun historical installers to work around a source-integrity guard.

## Validation boundary

See the accompanying validation JSON and test logs for exactly what ran in the
assistant workspace. Constructed ideal/corrupted traces test the contracts; they
are not new physical simulations. The original supplied reports are reviewed,
not substituted for the locally required full component recordings. Those new
Step43/44 canonical baseline recordings remain on codiserver and are hash-checked
there before simulation.

No Step45 native MuJoCo trial, GUI replay, Blender export, camera capture or
training has been executed in the assistant workspace. A download attempt for
the pinned engine did not obtain a usable binary. Local execution supplies the
physical acceptance result. General balance, human biomechanical calibration,
multi-person interaction, clothing and foot-proxy equivalence remain outside scope.

Primary inherited API reference:
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
The existing runner uses `mj_step` to advance physical state; the measurement
path does not integrate or repair state.
