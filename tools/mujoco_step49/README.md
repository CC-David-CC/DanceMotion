# DanceMotion Step 49 — support-aware controller comparison

## Run on codiserver

Step 48 established sampled force/torque witnesses for the original shallow bend.
It did not establish closed-loop balance. This experiment tests one new control
law, on the same reference and mechanical model, against the retained old law.

Save `DanceMotion-Step49-Support-Aware-Control.zip` in `~/Downloads/`:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step49-Support-Aware-Control.zip"
test ! -L tools
mkdir tools/mujoco_step49

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step49-Support-Aware-Control.zip" \
  tools/mujoco_step49

bash tools/mujoco_step49/run.sh \
  2>&1 | tee data/mujoco_step49_setup.log
SH
```

Reuse the existing `tools/mujoco_step34/.venv/bin/python`, NumPy and pinned
MuJoCo 3.14.0. No dependency installation, network, GPU allocation, Blender work,
rendering or training occurs. The tool directory and output names must be unused.
Keep the original full Step 47 dense recordings locally: the baseline comparison
requires their bytes, not just summary metrics. They are never overwritten.

Do not run concurrent source writers or rerun historical installers. The wrapper
sets BLAS/OpenMP worker counts to one for its subprocesses only.

## One fixed experiment

| Trial | Law | Timestep | Horizon |
|---|---|---:|---:|
| `old_bend_1000hz` | Original servo | 1 ms | 12 s |
| `old_bend_2000hz` | Original servo | 0.5 ms | 12 s |
| `balance_bend_1000hz` | New contact-aware policy | 1 ms | 12 s |
| `balance_bend_2000hz` | New contact-aware policy | 0.5 ms | 12 s |

Maximum physical integration budget: **72,000 steps**. Complete runs contain
12,001 or 24,001 dense states and 1,201 canonical states per trial. The preliminary
native controller probes use private states and perform zero integration steps.

Both old-law trials must reproduce the complete corresponding Step 47 recording
before either candidate trial starts: qpos, qvel, control, actuator forces, COM,
COM velocity, floor force and clock. The old canonical file digest and behavioral
verdict must also match. The source reference, initial state and model stay the
same. A prefix mismatch is an integrity stop, not a new physical result.

The unchanged target is: 0–1 s settle; 1–4 s bend; 4–6 s hold; 6–9 s rise;
9–12 s neutral recovery. Each knee targets 30 degrees; each hip and ankle targets
15 degrees in its existing prototype joint frame. Arms and torso retain neutral
local joint targets. There is no time/amplitude reduction or automatic retuning.

## What is genuinely new

This is a **new acceleration-level feedback and inverse-dynamics policy**, not
stronger old posture gains. At each integration instant it uses actual generalized
positions/velocities, actual COM, root orientation, mass/bias/passive terms and
current native floor-contact geometry. It does not replay Step 48's torque table.

Decision variables are bounded net motor torques and nonnegative coefficients of
four rays inside each available contact's Coulomb friction cone. Predicted
acceleration is eliminated using the mass matrix:

```
M * predicted_acceleration = S * motor_torque + J^T * proposed_load
                            - bias + passive
```

All six unactuated root equations are included. The motor map has zero free-root
rows. Only internal motor commands are sent to the physical engine. Neither
proposed contact forces nor a root force are applied to live state.

The objective jointly pursues reference joint accelerations, upright root
orientation, the reference COM trajectory, and small acceleration/velocity at
current contact points. These are **soft objectives**, not hard foot welds or a
guarantee that all tasks can be met. Hard bounds cover the existing motor limits
and the declared nonnegative friction-ray coefficients. The native optimizer is
MuJoCo's `mju_boxQP`; no additional numerical-solver package is required.

### Explicit, single candidate profile

The immutable profile is recorded in `plan.json` and `balance_math.PROFILE`:

- Joint tracking natural frequency: 8 rad/s, critically damped acceleration task.
- Root attitude: 6 rad/s; COM trajectory: 5 rad/s.
- Current contact velocity damping: 40 per second.
- Objective weights: posture 1, root attitude 5, COM 50, contact 200 divided by
  the number of contact points. Posture/root residuals are scaled by 10 rad/s²;
  linear residuals by 1 m/s². These numerical scales are part of the profile.
- Normalized effort regularization: 0.001. Motor variables are normalized by
  their own original torque bounds. Each friction-ray coefficient is bounded
  from zero to twice body weight; that is an optimizer guard, not a measured
  impact-force bound or a change to the actual contact law.
- At most 96 actual contact points; exceeding this budget stops instead of
  discarding contacts. Duplicate same-body points within 10 nm are consolidated
  using the smaller friction coefficient.

No profile search, warm-started trajectory replacement, adaptive gain changes,
controller switching on falling, or automatic promotion is included.

### Available contact is measured, not assumed

Only current native floor constraints with `efc_address >= 0` and nonpositive
contact distance can offer support in the optimizer. A geometrically touching
constraint need not already have a positive force under the previous command;
it may accept a proposed load. An airborne planned forefoot cannot provide a
force variable. Removed contacts disappear on the next call. Internal self-contact
is not counted as floor support. Non-foot floor contacts are represented through
the same policy after a fall; there is no special protective/recovery controller.

The proposal uses a conservative four-ray friction pyramid, inside the circular
cone. It is not a general contact optimizer or a proof of feasible rigid contact.
Acceleration-level contact objectives are soft. The actual MuJoCo dynamics keep
the original compliant contact law, and their reactions can differ substantially
from the proposed loads. Both values and the acceleration discrepancy are recorded.

The predictor does not include internal self-contact or joint-limit constraint
forces as optimization variables. Native physics still computes them, and the
unchanged collision/joint-limit scoring still evaluates the actual recording.
This is an explicit experimental limitation, especially after a fall.

### Reference and motor-interface boundaries

Desired joint position, velocity and acceleration come from the unchanged bound
reference and Step 48's tangent-space derivative routine. The candidate's COM
objective uses Step 48's declared constant approximately -1 mm vertical alignment
on its separate desired-geometry scratch data. This is not a live pelvis command;
original targets and scoring are unchanged. The actual body starts at the same
1 mm initial clearance and settles through native gravity/contact.

The original motors implement `net_torque = clamp(ctrl - kd * velocity)`.
The optimizer chooses **net torque** within the original limits; the command
conversion is explicitly `ctrl = requested_net_torque + kd * current_velocity`.
The refreshed native output is checked against that request. Native implicit
damping remains active between sampled commands. Old `kp` values remain historical
metadata for the baseline; they are not the new acceleration-task gains.

## Two shared interface changes, one simulation loop

The guarded installer backs up and replaces only:

```
tools/mujoco_step36/experiment.py
tools/mujoco_step47_r2/fall_observer.py
```

The runner accepts an explicit optional motor policy. Its default is the exact
old servo. Both alternatives use the same initialization, integration, actuator
routing audit, contact observer, canonical recording and state-integrity checks.
Tracking errors returned by a policy are recomputed independently by the runner.

The fall observer accepts an optional old-recording comparison. An old baseline
must reproduce every supplied state; a new controller has no old trajectory to
reproduce. Both use the same contact/event recorder. No duplication of the physics
loop or separate recovery path is introduced.

The new entrypoint validates the latest Step 48 receipt and exactly these two
source migrations, then calls the existing low-level model/runner binder. Old
experiment-selection loaders and historical receipts remain untouched; they
correctly describe their older source bytes. No `PYTHONPATH` workaround or copied
kinematics/controller implementation is used.

Exact backups go under `data/source_backups/step49-controller-boundary-<UTC>/`.
`data/step49_runner_installation.json` records the migration and is checked by
native execution. Repeat installation validates those bytes and the backups.
Publication is a guarded per-file replacement with best-effort rollback, not an
atomic multi-file transaction or filesystem lock. Concurrent user edits are not
erased by rollback. All earlier reports, traces, tests and model files stay intact.

## Qualification, recording and failure remain distinct

The original joint/phase tracking, height/tilt, floor/self-penetration, joint-limit,
foot-drift, foot-orientation, support and return-to-rest checks are retained.
The same lower-body metrics must show actual bending and recovery. Both candidate
timesteps must pass. A latched fall cannot become a successful bend because the
body later becomes quiet or reaches the end of the recording horizon.

Every trial observes the full twelve seconds unless execution integrity fails.
A fall alone does not stop observation. The body keeps trying the same target
with its selected controller. No pose/velocity reset, hidden root support, floor
snapping, or corrective edit of a recording is allowed.

Optimizer failure, excessive algebraic/KKT residual, nonfinite values, native
warnings, state mutation, unexpected applied/root force, incorrect actuator
output, or source conflicts stop execution. There is no silent fallback to a
second solver or the old servo. Partial recordings and a diagnostic failure file
are preserved when output creation has occurred.

The older head-floor impact problem is **unchanged**. Neither a well-recorded
fall nor a newly successful bend qualifies human impacts, tissue mechanics,
protective reactions or training data. No candidate is automatically deployed.

## Progress and replay

```
STEP49_PREFLIGHT_AND_CONTROLLER_BOUNDARY
STEP49_CONTRACT_TESTS_PASS
STEP49_CONTROLLER_BOUNDARY_INSTALLED
STEP49_INSTALLED_COLD_BINDING_AND_CONTRACTS
STEP49_CONTRACT_TESTS_PASS
STEP49_NATIVE_CONTROLLER_COMPARISON
STEP49_BIND_ACCEPTED_SUPPORT_AND_FAILED_BEND
MUJOCO_ACTUATION_VERIFIED ...
BALANCE_POLICY_NATIVE_CONTROLS_VERIFIED simulation_steps=0
STEP49_RUN old_bend_1000hz ...
STEP49_OLD_CONTROLLER_REPRODUCED ...
STEP49_RUN old_bend_2000hz ...
STEP49_OLD_CONTROLLER_REPRODUCED ...
STEP49_RUN balance_bend_1000hz ...
STEP49_RUN balance_bend_2000hz ...
SUPPORT_AWARE_CONTROL_EXPERIMENT_COMPLETE
```

Inherited `STEP36_...` and `STEP47_FAILED_PREFIX_REPRODUCED` messages are expected:
the installed shared runner and observer still perform those tasks.

The result is either `BOUNDED_SUPPORT_AWARE_BEND_ESTABLISHED` or
`SUPPORT_AWARE_BEND_NOT_ESTABLISHED`. Both completed outcomes are replayable.
Only after the experiment-completion marker:

```bash
cd ~/Projects/DanceMotion
tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step36/replay.py \
  --output-name mujoco_step49 \
  --trial balance_bend_1000hz \
  --speed 0.5
```

Watch the bend, feet and body sway, the hold, and return to standing. A failure
remains visible. The generic per-trial replay status is
`BOUNDED_JOINT_MOTION_ESTABLISHED` or `JOINT_MOTION_NOT_ESTABLISHED`. Loop restart is
playback, not a physical reset inside the run.

## Return and recovery

Send `data/mujoco_step49_return.zip`, terminal output and your replay observation.
The return includes reports, native control-probe results, floor/COM diagnostic
streams and candidate proposed-versus-measured control streams. Full native and
canonical trajectories stay locally in `data/mujoco_step49/` for existing replay.

On an execution stop, keep partial outputs and send `data/mujoco_step49_setup.log`
and `data/mujoco_step49/failure.json` when present. Errors before output creation
cannot write that sidecar. Do not delete directories or reinstall historical
packages to bypass a guard.

## Validation boundary

See the external validation JSON and evidence ZIP for exactly what ran in the
assistant workspace. Constructed algebra tests, explicitly artificial engine
interfaces and inherited tests are not native dynamics. They test source
compatibility, bounded optimization algebra, actual-state feedback dependency,
recording, failure handling and installation. The delivered code checks the
native optimizer, Jacobian derivatives, command interface and supplied baseline
recordings on codiserver before accepting a new movement result.

MuJoCo 3.14.0 was not available in the assistant workspace. No new Step 49 native
simulation, motor-policy success, GUI replay, render or training has been
established in advance. Original dense Step 47 traces remain on codiserver and
are verified there, not fabricated from their report summaries.

Primary implementation references:
- https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
  (`mju_boxQP`, `mj_solveM`, `mj_jacDot`, `mj_jacSubtreeCom`, `mj_applyFT`)
- https://mujoco.readthedocs.io/en/3.14.0/computation/index.html
