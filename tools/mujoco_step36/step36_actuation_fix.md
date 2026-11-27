# Step 36 — disabled-actuation telemetry repair

## Diagnosis
The native channel probe and powered no-contact trial passed. The next trial
sets MuJoCo's global `mjDSBL_ACTUATION` bit. In MuJoCo 3.14.0,
`mj_fwdVelocity` zeroes `actuator_velocity` in that mode, while `qvel` still
contains actual generalized velocity. `mj_fwdActuation` zeroes both
`actuator_force` and `qfrc_actuator`. Comparing the disabled actuator velocity
array to moving joint velocities is therefore an invalid audit invariant.

Primary source: https://raw.githubusercontent.com/google-deepmind/mujoco/3.14.0/src/engine/engine_forward.c
See `mj_fwdVelocity` and `mj_fwdActuation`. The API describes generalized
velocity and actuator-output velocity as distinct data fields:
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APItypes.html

This is a harness bug, not evidence that the torque controller cannot stand.
The original run stopped during the passive comparison, before either powered
hold. Its missing final report is intentional incomplete-run behavior; replay
cannot play a hold that has not been run.

## The corrected invariant
The audit now reads the engine's actual disableflags. There is no independent
caller-supplied audit mode. The requested trial mode is checked against the
engine flag before initialization and at every sampled state.

* Enabled: retain the 1e-8 joint-axis velocity test, bounded affine torque law,
  generalized torque mapping, free-root and external-force checks.
* Globally disabled: require exactly zero native actuator velocity, actuator
  force, and generalized actuation force. Physical joint velocity can be nonzero.
* Both: reject nonfinite values, root motors, and external applied forces.

No tolerance is increased. No telemetry, state or engine flag is repaired by
an audit. Gains, torque limits, mass, contacts, integrator, timestep, durations,
standing criteria and experiment order remain unchanged.

## Native regression
Before any trial, the existing actuator probe now also exercises two signed
nonzero-velocity fixtures in enabled -> disabled -> enabled order. Its six states
must pass, and 30 deliberate telemetry/force corruptions must be rejected.
It records that the old invariant would fail in the disabled states. It uses
isolated MjData, restores model flags and does not step the physical model.

The complete experiment is still the same five trials. Behavioral failure is
retained as STANDING_NOT_ESTABLISHED; it is not an execution error or a reason
to loosen criteria. The regression proves mode handling, not balance.

## Install
Save `dancemotion_step36_actuation_fix.py` in ~/Downloads, and from the project:

```bash
tools/mujoco_step34/.venv/bin/python -u \
  ~/Downloads/dancemotion_step36_actuation_fix.py --apply
```

The installer checks the intended old files, stages and runs both the unchanged
34-test posture suite and the new 27-test audit suite, then backs up and replaces
only `tools/mujoco_step36/experiment.py` and `replay.py`. It adds
`test_actuation_modes.py` and this guide in that same folder. New tests use NumPy
from the existing environment; neither suite imports or executes native MuJoCo.

It does not install dependencies, change prior steps, or edit Blender/source
motion. Do not edit the same files concurrently. File replacements are individual
atomic operations, not a multi-file transaction; rollback is guarded best effort.
Exact complete reinstallation is recognized. Partial/conflicting edits stop.

## Run with a new output name
Do NOT rerun the original run.sh: it correctly refuses the existing failed
output directory. Keep that directory, its failure.json, traces and log.

```bash
tools/mujoco_step34/.venv/bin/python -u \
  tools/mujoco_step36/experiment.py \
  --project . --output-name mujoco_step36_fixed
```

Successful execution ends in POSTURE_HOLD_EXPERIMENT_COMPLETE plus either
BOUNDED_POSTURE_HOLD_ESTABLISHED or STANDING_NOT_ESTABLISHED. Both indicate a
completed, replayable experiment; only the former passes both nominal holds.
`data/mujoco_step36_fixed` must be unused. Nothing is merged into the failed run.

## Replay only after completion

```bash
tools/mujoco_step34/.venv/bin/python tools/mujoco_step36/replay.py \
  --output-name mujoco_step36_fixed --trial hold_1000hz
```

Missing/incomplete reports now give a direct explanation instead of a Python
FileNotFoundError traceback. Completed failed holds remain replayable. No second
simulation is run and no source state/files are changed by the viewer.

## Return evidence
Return terminal output and `data/mujoco_step36_fixed/report.json` and
`actuation_report.json`. If execution stops, return
`data/mujoco_step36_fixed/failure.json` and `data/mujoco_step36_fixed_setup.log`.
The controller profile is unchanged; no need to upload old geometry logs.

## Delivery evidence boundary
27 new NumPy/unit tests and 34 inherited standard-library tests were executed
against copies of the supplied source and receipts. Control-flow doubles are
explicitly artificial and are not native simulation evidence. Native MuJoCo
3.14.0 could not be retrieved in the assistant workspace; the native six-state
probe and full five-trial run remain operator acceptance steps.
