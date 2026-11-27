# DanceMotion Step 48 — support-load probe before balance feedback

## What you do

Save the archive as `~/Downloads/DanceMotion-Step48-Support-Load-Probe.zip`.
From codiserver:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step48-Support-Load-Probe.zip"
test ! -L tools
mkdir tools/mujoco_step48

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step48-Support-Load-Probe.zip" \
  tools/mujoco_step48

bash tools/mujoco_step48/run.sh \
  2>&1 | tee data/mujoco_step48_setup.log
SH
```

Reuse `tools/mujoco_step34/.venv/bin/python` and MuJoCo 3.14.0. No downloads,
installation, GPU allocation, rendering, training, source replacement or new
physical simulation. Tool and output paths must be unused. Do not delete old
results to bypass a guard or edit sources while the probe runs.

Return `data/mujoco_step48_return.zip` and the terminal output. **There is no
new replay to open.** The program evaluates private analysis states and does
not advance a simulation clock.

## Why this comes before the controller change

Step 46 did not perform the intended bend/rise. Step 47 preserved its failure
and recorded the landing, which exceeded the floor-penetration quality budget.
Those results remain unchanged. The new question is narrower:

> Can the original desired bend be supported by admissible foot forces and the
> existing bounded internal motors, and how do those torques differ from the
> existing servo's output when its joint-angle error is zero?

The old law is `ctrl = Kp * joint_error + qfrc_bias`, followed by native actuator
velocity damping and torque limits. A floating body supported by the floor also
receives generalized force `J_contact^T * f`. Therefore inverse dynamics for a
prescribed supported motion must account for that load:

```
M(q) qdd + bias(q, qd) - passive(q, qd) = motor + J_contact(q)^T f
```

There are six unactuated free-root rows. They must be balanced by the proposed
support forces; the audit must not hide their residual in a fictional root
motor. The remaining rows give the required internal motor torques. This is a
force-accounting probe, not yet a new balance controller. A difference from the
old feedforward does not by itself prove the unique cause of the recorded fall.

The next controller design should depend on this result rather than simply
increase gains or put another corrective term on an unexamined force model.

## One original reference, two related calculations

The probe reuses the corrected Step 47 revision-2 shared loader and the installed
Step 46 `BoundTimeline`. It verifies the exact bound bend reference against the
failed trial's descriptor. Knee amplitude is still 30 degrees, hips/ankles still
15 degrees, and the schedule still spans 12 seconds.

At every original 100 Hz reference instant (1,201 samples from 0 through 12 s):

* **Static calculation:** freeze that desired configuration, with zero velocity
  and acceleration. Seek a gravity-support witness.
* **Timed calculation:** retain that configuration and use tangent-space central
  differences of the same reference to estimate its prescribed velocity and
  acceleration. Include inertial and passive-force terms in the support demand.

The second calculation is not an observed physical trajectory. Derivative
estimates use 1 ms and 0.5 ms stencils at every sample; their differences must
remain within predeclared numerical checks. Stationary endpoint extension is
explicit. This fixed-axis reference profile has no arbitrary rotation blending.

No posture target, old recording, controller gain, torque bound, inertia, geometry,
friction, floor response or self-contact setting is changed. No candidate torque
is applied to a new simulated body. The old controller is evaluated only on
private scratch data to compare its actual actuator output with the algebra.

## Ideal support geometry — explicitly different from a soft-contact simulation

The analysis uses four inherited material points: the heel and forefoot on each
mechanical sole. Native checks confirm their agreement with the accepted sole
vertices. They form a coplanar rectangle for this symmetric, flat-footed bend.
These points are a conservative subset of possible sole contact locations, not
the entire foot surface or the previously observed instantaneous contact hull.

The original physical trials start with 1 mm of ground clearance for settling.
A rigid-support calculation cannot assume contact across that gap. This probe
therefore applies one constant **approximately -1 mm vertical translation to its
private analysis copy of the desired reference**, placing those four points on
the floor plane. That offset is recorded in `plan.json`. It does not modify the
canonical reference, any existing file or any physical trial. Joint targets,
velocities and accelerations are unchanged by the constant translation.

The ideal contact forces are not assumed to equal what the existing compliant
floor law generates at zero penetration. A valid inverse-dynamics witness is
necessary design evidence, not proof of soft-contact equilibrium or stability.

## A sufficient witness, not a hidden optimizer

For this first sagittal bend, use one deterministic force allocation:

1. Infer the required center of pressure from the full required free-root wrench.
2. Distribute vertical load bilinearly over the four rectangular support points.
3. Distribute horizontal force in the same proportions.
4. Independently check all three force and all three moment components, including
   yaw; nonnegative normal loads; circular Coulomb friction; and internal torques.

The friction coefficient is conservatively taken from the unchanged compiled
floor/sole material values. Forces and torques are **never clipped to pass**.
A negative force, unsupported yaw moment or over-limit torque remains visible.

A passing allocation is one explicit sufficient witness under these assumptions.
A failed allocation is reported as **no witness found by this probe**, NOT a proof
that every possible contact distribution is infeasible. There is no automatic
retuning, search over easier targets, stronger motor choice or source promotion.

Both the allocation and its limits are named in the plan and report. No general
walking, arbitrary stance, contact-switching or recovery capability is implied.

## Native checks before the sample sweep

Five private configurations (0, 2.5, 5, 7.5 and 12 s) check:

* The static free-root wrench against total mass, gravity and the compiled COM.
* Contact Jacobians against independent finite differences of point positions.
* The inherited support points against actual accepted mechanical-sole vertices.

At each sample, recursive inverse dynamics is cross-checked against the mass
matrix plus bias. Point-force mapping by `J^T f` is checked against native
`mj_applyFT`. The old servo output is checked against native actuator telemetry.

All of these are zero-step calculations. Calls to `mj_integratePos` in the
Jacobian check perturb a **copied configuration** by a coordinate increment;
that API operation is not a MuJoCo physics timestep or a resumed trial.

The probe rejects source/hash conflicts, nonfinite values, engine warnings,
changed state/time during analysis, incomplete schedules, missing free-root
accounting, unexpected actuator wiring, existing outputs and symbolic-link
paths. It never weakens the previous movement or collision-quality criteria.

## Outputs and interpretation

Expected progress:

```
STEP48_CONTRACT_AND_COLD_START_TESTS
STEP48_CONTRACT_TESTS_PASS
STEP48_NATIVE_SUPPORT_LOAD_PROBE
STEP48_BIND_RETAINED_BEND_AND_FALL
SUPPORT_LOAD_NATIVE_CONTROLS_VERIFIED
STEP48_SUPPORT_SAMPLE 1/1201 ...
...
SUPPORT_LOAD_PROBE_COMPLETE
```

The support outcome is:

```
SAMPLED_REFERENCE_SUPPORT_WITNESSES_FOUND
```

or:

```
REFERENCE_SUPPORT_NOT_ESTABLISHED_BY_THIS_PROBE
```

Neither says the body successfully bends or stays balanced. The original result
remains `LOWER_BODY_MOTION_NOT_ESTABLISHED`. Every sample keeps the required load,
force allocation, free-root residual, all 35 required torques, original zero-error
motor output, and the difference between them. The `difference / Kp` value is an
algebraic comparison, not a prediction of a stable joint error or a gain setting.

Files:

```
data/mujoco_step48/plan.json
data/mujoco_step48/native_probe.json
data/mujoco_step48/support_loads.jsonl.gz
data/mujoco_step48/report.json
data/mujoco_step48_return.zip
```

If witnesses pass, they establish a concrete force/torque basis for the next
load-aware feedforward and balance-feedback experiment. If they do not, inspect
which assumption or bound failed before implementing that controller. Full
balance still needs actual-state feedback and a closed-loop trial; ideal reference
force feasibility alone is insufficient.

Impact-quality work remains separate. The recorded head/floor penetration is
not repaired or qualified by this probe. The old failed falls remain diagnostic
evidence, not automatically approved human-fall training data.

On `STEP48_STOP`, preserve all partial files and return
`data/mujoco_step48_setup.log` and `data/mujoco_step48/failure.json` when it exists.
An error before the output directory is created cannot produce that sidecar.

## Validation boundary

The accompanying validation file describes tests actually performed in the
assistant workspace. Constructed force and torque fixtures test the calculations;
actual reference and source checks test compatibility. They are not new native
MuJoCo evidence. The pinned engine could not be obtained here. This package's
native inverse-dynamics calculations must therefore be accepted on codiserver.
No closed-loop controller or successful bend is claimed in advance.

Primary references for the native operations and contact-dynamics equation:

* https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
* https://underactuated.mit.edu/multibody.html
* https://underactuated.mit.edu/humanoids.html
