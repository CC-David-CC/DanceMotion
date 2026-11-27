# DanceMotion Step 47 revision 2 — repair cold-start binding, retain the fall

## Revision 2: import-order repair

The original package imported `lower_reference` and `lower_metrics` before calling
`lower_study.bind_shared(root)`. Those helpers need `joint_timeline`, which is
made available by that existing shared binder. A fresh native entry process
therefore failed with `ModuleNotFoundError` before creating its output directory
or importing MuJoCo. Observer/artificial-runner tests did not exercise this
startup path.

Revision 2 imports `lower_study`, calls its existing shared binder once, and only
then imports the two clients. It does not add a second dependency loader, a
`PYTHONPATH` workaround, a replacement timeline, or an exception fallback.
Six new regression tests start isolated Python subprocesses against the actual
installed source graph. They check clean loading, repeated binding, module
identity, and rejection of foreign lower-body/timeline modules. Importing the
native engine is expressly forbidden during these startup tests.

Extract into **`tools/mujoco_step47_r2`**; leave the original tool directory and
failed setup log untouched. Outputs intentionally retain **`data/mujoco_step47`**
and **`data/mujoco_step47_return.zip`**, so the original replay/return commands
remain correct. The reported import failure occurred before output creation.
Existing output paths are still refused; never delete them to force a rerun.

Only this package's `fall_study.py`, `run.sh`, README and hash manifest are revised,
and `test_startup.py` is added. Its original 41-test file, observer, measurements,
checkpoint, physical experiment, and all older project files are unchanged.
The updated package manifest describes the revised files; historical manifests
and reports are not rewritten.

## Purpose

Step 46 attempted a shallow bend and rise. Both trials failed and stopped at the
original height/tilt cutoff around 5.505 seconds. This is not an intended fall and
must not be relabeled a successful bend. The immediate question is what the same
powered controller and physical body do after that cutoff, including body–floor
contact and any subsequent low-speed interval.

No balance fix is claimed. No gains, masses, geometry, joint ranges, contact law,
friction, target amplitudes, target timing or torque bounds change. No existing
file is replaced; there is no installer. Old recordings remain immutable.

## Run on codiserver

Save `DanceMotion-Step47-Fall-Observation-r2.zip` in `~/Downloads/`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step47-Fall-Observation-r2.zip"
test ! -L tools
mkdir tools/mujoco_step47_r2

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step47-Fall-Observation-r2.zip" \
  tools/mujoco_step47_r2

bash tools/mujoco_step47_r2/run.sh \
  2>&1 | tee data/mujoco_step47_r2_setup.log
SH
```

The new tool directory, output directory and return ZIP must be unused. Reuse the
existing `tools/mujoco_step34/.venv/bin/python` and MuJoCo 3.14.0. No dependency
installation, network, GPU allocation, Blender export, rendering or training.
Do not edit sources or run concurrent writers during the experiment.

## The smallest architectural change: no source patch

The installed `experiment.run_trial` already supports a fixed observation horizon
via its existing `check_fall=False` argument. Step 47 uses that existing interface
instead of weakening the fall thresholds or replacing/copying the integrator.

The original 0.55 m pelvis-height / 60 degree pelvis-tilt test is measured by a
read-only observer and latched as an event. The **same simulation continues**.
It is not resumed from a pose file or reset at the event. The original actuator
law remains powered and follows the original target clock, including the requested
rise at 6–9 seconds and neutral target at 9–12 seconds. There is no newly invented
protective response, motor shutoff, gain change or recovery controller.

One native invocation of the existing runner executes each complete trial. The
existing contact observer still calculates the recorder's contact fields. A
wrapper uses that same observation call to write a separate diagnostic stream;
it does not alter the observer's returned measurements or live physical state.

The old `check_fall=True` behavior remains unchanged for older bounded-controller
tests. All old test files remain untouched. This is a real distinction between
an observation horizon and a task outcome, not a special case to pass a failed bend.

## Fixed experiment

| New trial | Original prefix to reproduce | Timestep | Observation horizon |
|---|---|---:|---:|
| `bend_observed_1000hz` | `bend_rise_1000hz` from Step 46 | 1 ms | 12 seconds |
| `bend_observed_2000hz` | `bend_rise_2000hz` from Step 46 | 0.5 ms | 12 seconds |

Maximum physical integration count: **36,000 steps**. Complete observations
contain 12,001 / 24,001 native records and 1,201 canonical states per trial. The
short native actuator and contact-measurement probes do not integrate physics.

Each new simulation starts from the same original neutral state. It checks every
old dense state against the new result before proceeding beyond the old endpoint:
qpos, qvel, controls, actuator forces, center of mass, COM velocity and floor
reaction. The exact old recorded time is also checked. Prefix tolerances are
explicit in `fall_metrics.PREFIX_ABS_TOL` and the plan; they are independent of
behavioral limits. A mismatch is an integrity error, not a changed fall to accept.
The event must occur at the same integration index as the old cutoff.

This requires the original `.jsonl.gz` files still present under
`data/mujoco_step46/`. They are hash-checked locally, not regenerated from the
summary report. All source hashes in the Step 46 receipt are verified before
execution and checked again before publishing the final report.

## What is measured

The dense diagnostic sidecar retains the original timestamp and integration index,
actual COM and velocity, intended-pose COM, pelvis height/tilt, ground contacts,
contact points, forces, moments and per-group floor reaction. Groups are left
mechanical sole, right mechanical sole and other body surfaces. Internal body–body
contact is never counted as floor support. The summed contact forces must match
the existing contact observer at every state.

The intended COM is calculated using a separate scratch `MjData` and kinematics
of the unchanged desired pose. No live state is assigned or corrected. It is a
reference measurement, not a new controller input or a force-feasibility proof.

Recorded first-occurrence events include:

- Crossing the original nominal upright tilt and height-loss limits.
- Crossing the original fall cutoff (a late posture-loss threshold, not the onset
  of imbalance).
- First non-sole floor load above the existing 1 N measurement threshold, naming
  the contacting geometry. This is an operational landing-contact observation,
  not a biomechanical injury assessment.
- First loss of all active floor contacts after initial settling.
- First COM projection outside the instantaneous load-bearing contact-point hull,
  when a nondegenerate hull exists. This is diagnostic only, **not a sufficient
  dynamic stability or fall test**.
- First post-fall half-second interval with non-sole support and low measured
  speeds. Thresholds: COM and root translation at most 0.05 m/s, every angular
  velocity DOF component at most 0.1 rad/s. This is a low-generalized-speed dwell,
  not proof of whole-body recovery, human rest or physically calibrated impact.

The ground wrench includes contact torques and actual world contact locations,
including small negative contact-point heights. Planar center of pressure is
computed on z=0 only when total upward force exceeds 1 N. Contact-hull points
require active normal force above 1 N. No-contact/point/line hulls have undefined
signed margin, represented by null—not an invented zero. The hull is an
instantaneous contact set, not the full geometric footprint of the shoes.

A separate zero-step native two-box probe checks contact-frame conversion, group
accounting, a symmetric support polygon and center of pressure. It is measurement
instrument qualification, not validation of a mannequin landing.

## Completion, task success and mechanical quality are separate

A completed recording is not a successful bend. All original joint/phase/posture,
contact, foot-drift, support and return-to-rest checks are applied unchanged. A
latched fall additionally makes `no_recorded_fall_event` false even if the body
later returns upright. Original Step 46 results are never rewritten.

Contact and joint-limit quality are reported separately against the previous
5 mm floor/self-penetration and 1 degree joint-limit-excursion budgets. Excessive
penetration remains a failed qualification; neither poses nor criteria are fixed
in postprocessing. Raw failed/invalid examples remain available for inspection,
but are **not automatically approved as training data**.

The fixed horizon is not extended until a desired result appears. Settling may or
may not occur. "Aftermath recorded" requires the horizon to finish, the original
fall event to be preserved, at least one second after that event, and a measured
non-sole landing contact. Low-speed dwell is reported separately.

The same runner still stops for nonfinite state/acceleration, engine warnings,
clock jumps, unexpected motor routing, external applied force or live state
mutation. A numerical-integrity stop leaves partial outputs and `failure.json`,
not a fabricated complete recording.

## Progress and outputs

```text
STEP47_COLD_STARTUP_CHECK
STEP47_COLD_STARTUP_VERIFIED
STEP47_CONTRACT_TESTS_PASS
STEP47_BIND_FAILED_BEND_EVIDENCE
MUJOCO_ACTUATION_VERIFIED ...
FALL_CONTACT_MEASUREMENTS_NATIVE_VERIFIED simulation_steps=0
STEP47_OBSERVE bend_observed_1000hz ...
STEP36_PROGRESS ...
STEP47_FAILED_PREFIX_REPRODUCED ...
STEP36_PROGRESS ...       # continues beyond the former cutoff
STEP47_RECORDED ...
...
FALL_OBSERVATION_EXPERIMENT_COMPLETE
FALL_AFTERMATH_RECORDED   # or FALL_AFTERMATH_NOT_FULLY_OBSERVED
Original bend remains: LOWER_BODY_MOTION_NOT_ESTABLISHED
Prior proxy budgets satisfied: True/False
```

The inherited `STEP36` markers come from the unchanged runner. Progress times are
simulated times, not a wall-clock duration estimate.

New files appear under `data/mujoco_step47/`: the original model copy, plan,
actuation and measurement-probe reports, two dense actual/target recordings, two
canonical recordings, two diagnostic streams, per-trial evaluations, `events.json`
and `report.json`. No earlier source or result is replaced.

A return ZIP is created as `data/mujoco_step47_return.zip`, containing the report,
event summary, plan, measurement probe and both compressed contact/COM diagnostic
streams. The higher-volume native qpos/qvel/target and canonical body-state
recordings stay local. The diagnostics allow review of support changes before
and after the fall without another data-collection run.

## Replay after experiment completion

```bash
cd ~/Projects/DanceMotion

tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step36/replay.py \
  --output-name mujoco_step47 \
  --trial bend_observed_1000hz \
  --speed 0.5
```

The viewer uses the new recording. A per-trial `JOINT_MOTION_NOT_ESTABLISHED` and
failed criteria are expected, not a new replay defect. Watch the bend, loss of
posture, body–floor contact and subsequent behavior. The controller is still
attempting the original schedule. The viewer's loop restart is not a physical
reset inside the saved run. No new simulation is executed during replay.

## Return evidence

Return `data/mujoco_step47_return.zip`, terminal output and your replay observation.
On an execution stop, preserve partial output and return
`data/mujoco_step47_r2_setup.log` plus `data/mujoco_step47/failure.json` when present.
No additional upload is required before running; original dense prefixes are
verified on codiserver.

## Validation boundary

The revision-2 validation record distinguishes real shared-module binding from
constructed measurement and artificial-engine tests. No native Step 47 simulation
or GUI replay has been performed for this repair. The original Step 46 dense fall
recordings remain on codiserver and are not reconstructed from report summaries.
Your local experiment supplies the native continuation and landing evidence.

This remains one engineering mannequin with uncalibrated masses, broad joint
limits, excluded attachment pairs and simplified rigid collision surfaces. It is
not a validated human fall, protective reflex, injury model, recovery controller,
fall-tracking neural network or training-ready dataset.

Primary API documentation used for the measurement implementation:
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
https://mujoco.readthedocs.io/en/3.14.0/programming/simulation.html
