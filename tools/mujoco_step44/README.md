# DanceMotion Step 44 — isolated torso motion

## Action

Step 43 is complete. Run this new experiment on **codiserver**, using the existing
MuJoCo environment. No additional source or trajectory upload is required.

Save `DanceMotion-Step44-Torso-Motion.zip` in `~/Downloads/` and run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step44-Torso-Motion.zip"
test ! -L tools
mkdir tools/mujoco_step44

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step44-Torso-Motion.zip" \
  tools/mujoco_step44

bash tools/mujoco_step44/run.sh \
  2>&1 | tee data/mujoco_step44_setup.log
SH
```

The new tool directory and `data/mujoco_step44` must be unused. Keep previous
results. Do not rerun old installers, change controller gains, or delete a failed
run to force a retry. There is no package download or dependency installation.

## The experiment

The desired chest turns approximately **10 degrees relative to the pelvis**:
5 degrees at the existing lumbar ball joint and 5 degrees at the existing
thoracic ball joint. The root is not commanded to turn. Both signed directions
occur in one continuous fourteen-second trial.

| Time | Desired spine motion |
|---|---|
| 0–1 s | Neutral; initial settling |
| 1–3 s | Turn left: lumbar +5 degrees, thoracic +5 degrees |
| 3–4 s | Hold the +10-degree relative chest target |
| 4–6 s | Return to center |
| 6–7 s | Remain centered |
| 7–9 s | Turn right: lumbar -5 degrees, thoracic -5 degrees |
| 9–10 s | Hold the -10-degree relative chest target |
| 10–12 s | Return to center |
| 12–14 s | Final recovery |

Angles refer to the engineering rig's parent-relative axes. Positive rotation
about canonical +Z turns local forward (+Y) toward left (-X). These are not
clinical anatomical angles or calibrated human range-of-motion claims.

The arm, neck, wrist and lower-body **local joint targets stay neutral**. Their
world positions are not locked: the arms naturally follow the turning torso,
and the actual pelvis/feet can respond to forces. There are no welded feet,
root motors, external supports, resets between phases, or hidden recovery.

Three trials are fixed before execution:

| Label | Rate | Attempted duration |
|---|---:|---:|
| `symmetric_reference_1000hz` | 1,000 Hz | 12 s |
| `torso_turn_1000hz` | 1,000 Hz | 14 s |
| `torso_turn_2000hz` | 2,000 Hz | 14 s |

At most **54,000 integration steps**. The symmetric baseline must reproduce the
previously accepted complete canonical recording before either torso trial.
Both torso runs must pass for the overall torso result to pass. Each includes
both turn directions. A fall is retained as a failed behavioral outcome; later
planned torso trials still run unless execution integrity fails.

This step intentionally does **not** combine the turn with moving arms. Establish
the isolated spine movement before attributing any later combined failure.

## The reference abstraction

This package adds one **named-joint timeline**, used for the symmetric baseline
and torso test. Each track names an existing internal joint, its fixed local axis,
and a quintic scalar angle curve on a common clock. Unlisted joints retain their
initial local target. Binding rejects unknown joints, root/fixed-frame targets,
wrong hinge axes and out-of-range desired motion.

The bilateral, unilateral and staggered-arm recipes are represented by the same
tracks and evaluator in regression tests. The five previous arm target sequences
are reproduced exactly at their saved 100 Hz sample grids. Historical arm modules
remain unchanged as evidence and comparison oracles; they are not a parallel
physical execution path for this experiment.

No existing file is replaced or patched. This is simpler than extending an
arm-specific interface with torso switches or rewriting historical receipts.
The generic scorer handles commanded tracks and all uncommanded controlled joints.
Its named relative-orientation observation handles the chest/pelvis relationship.
The existing controller, integration loop, contact observer, canonical decoder,
and replay program are reused. There is no second simulator or controller.

The current track profile supports fixed-axis rotations with scalar curves,
not arbitrary multi-axis joint trajectories. The reference function sees time,
not live engine state. It supplies targets, never overwrites actual body state.

## What is unchanged

The exact accepted model XML, engineering inertias, joint ranges, 609 enabled
self-contact pairs, 57 attachment exclusions, floor law, 5 ms normal self-contact
response, torque limits and controller gains are preserved. The numerical
posture/contact criteria are read from the accepted scorer and checked against
the existing controller criteria. Nothing is rendered or trained.

The immediate accepted checkpoint is the supplied Step 43 report. Its current
source/input hashes are verified, followed by the existing earlier bindings.
The actual baseline recording and physical XML are digest-checked. Inputs are
checked again before publishing the completion report. Hashes provide provenance,
not independent attestation of the original native run. Concurrent writers are
not supported; the checks are not a filesystem lock.

## Measurement: a root swivel cannot pass as spinal motion

Six zero-step native kinematic controls verify chest-relative-to-pelvis rotation:
neutral, positive/negative spine turn, root-only turn, and combined root/spine
orientations. The root-only control must measure zero relative turn.

For actual trials the recorder retains original actual and target states. A
postpass rereads every dense integration sample and recomputes quaternion-aware
joint error, rather than inferring successful movement from a good endpoint.

Each spine joint must reach its **signed** target in both nonzero hold windows.
The mean signed achieved angle must be at least 75% of the commanded angle.
This supplements, rather than relaxes, the earlier maximum-reach test. The chest
must also achieve at least 75% of its signed +/-10-degree heading **relative to
the pelvis**. A rigid spine with a turning root, opposite joint twists that cancel,
or turning the wrong way cannot meet these requirements.

Relative orientation uses `inverse(world_pelvis_rotation) * world_chest_rotation`.
Tracking uses the full relative quaternion geodesic; signed heading uses the
chest's local +Y axis projected into the pelvis XY plane. Pelvis world heading
and ankle heading changes after settling are reported separately as diagnostics,
not newly imposed world-space constraints.

The existing limits remain: 5-degree RMS joint tracking, 15-degree instantaneous
worst controlled-joint error, 10-degree root tilt, 0.1 m height loss, 1-degree
joint-limit excursion, 5 mm floor/self penetration, 20 mm foot-landmark drift,
feet-only external support, and 5% aggregate actuator saturation. Some floor
contact must persist after initial settling. The final second retains the
quietness and average weight-support requirements.

Every controlled joint, including uncommanded arms, is measured separately in
every declared knot interval after the first 0.5 s. Relative chest/pelvis error
also receives phase checks. Each phase must satisfy the same 5-degree RMS bound;
missing/partial phases cannot pass. A successful long average cannot hide a
short bad transition. An incomplete fall remains a behavioral failure rather
than a missing-data exception. Corrupt clocks/labels/counts are integrity errors.

Independent capsule audits reuse the original 95 arm-pair scope and all 265
enabled capsule pairs at 100 Hz. Native tracking/contact observations cover each
integration state. Neither is continuous-time collision certification.

## Completion and replay

Expected markers:

```text
STEP44_CONTRACT_TESTS_PASS
STEP44_NATIVE_TORSO_TRIALS
STEP44_BIND_ACCEPTED_COORDINATION_CHECKPOINT
STEP44_MODEL_BOUND ...
MUJOCO_ACTUATION_VERIFIED ...
TORSO_RELATIVE_ORIENTATION_NATIVE_VERIFIED cases=6 ...
STEP44_NAMED_TARGET_GEOMETRY_VERIFIED
STEP44_RUN symmetric_reference_1000hz ...
STEP44_SYMMETRIC_BASELINE_REPRODUCED
STEP44_RUN torso_turn_1000hz ...
STEP44_RUN torso_turn_2000hz ...
TORSO_MOTION_EXPERIMENT_COMPLETE
```

The shared runner still prints `STEP36_TRIAL` and `STEP36_PROGRESS`; this is
expected. Progress times are simulated times, not wall-clock estimates.

Final outcome:

```text
BOUNDED_TORSO_MOTION_ESTABLISHED
```

or:

```text
TORSO_MOTION_NOT_ESTABLISHED
```

Both completed outcomes preserve reports and replayable physical recordings.
Per-trial replay uses the generic `BOUNDED_JOINT_MOTION_ESTABLISHED` or
`JOINT_MOTION_NOT_ESTABLISHED` label. The final experiment result requires both
torso timesteps. A real execution/engine error stops with `STEP44_STOP` and
preserves diagnostic files when possible; do not replay without completion.

After `TORSO_MOTION_EXPERIMENT_COMPLETE`:

```bash
cd ~/Projects/DanceMotion

tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step36/replay.py \
  --output-name mujoco_step44 \
  --trial torso_turn_1000hz \
  --speed 0.5
```

Watch shoulders/chest turning relative to the pelvis, both directions, smooth
returns, arm attachment, foot motion and body sway. The arms keep their local
rest angles, so they move with the torso. A loop restart is a replay reset, not
an event inside the recording. The viewer shows actual mechanics, not ideal
reference poses, and does not integrate again.

## Return evidence

Return terminal output and these files:

```text
data/mujoco_step44/report.json
data/mujoco_step44/target_geometry.json
data/mujoco_step44/relative_orientation_probe.json
```

Include your visual observation. Keep the compressed traces locally. On a stop,
return `data/mujoco_step44_setup.log` and `data/mujoco_step44/failure.json` when
present; keep partial outputs. No source reinstall or deletion is needed.

## Validation boundary

The accompanying validation record separates reference/geometry calculations,
constructed-array scoring tests, inherited regressions and native execution.
The assistant workspace has not executed new MuJoCo 3.14.0 trials; the pinned
wheel could not be retrieved there. Passing contract tests do not predict that
the physical torso experiment will pass. The codiserver run is native acceptance.

The inherited mannequin is not a validated human biomechanical model. Soft
contact, approximate soles, joint attachment exclusions and geometric mass
assumptions remain. There is no general balance planner, learned policy,
locomotion, combined torso/arm choreography, multi-person dynamics, camera
capture or training in this step.

Primary engine interfaces used without modification to the existing runner:
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
`mj_kinematics` supplies the zero-step orientation controls; `mj_step` in the
existing runner advances dynamics; `mj_differentiatePos` supplies quaternion-aware
joint-error coordinates during postprocessing.
