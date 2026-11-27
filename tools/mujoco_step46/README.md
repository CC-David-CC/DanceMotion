# DanceMotion Step 46 — shallow two-foot bend and rise

## Purpose

Step 45's upper-body coordination passed all four trials and was visually accepted.
Now attempt the first lower-body phrase with **neutral upper-body joint targets**.
This isolates the legs before combining their new movement with arms/torso.

The controller, physical model, 5 ms self-contact response, floor, joint ranges,
actuator bounds, integration loop and replay implementation stay unchanged.
No native outcome is assumed in advance. A failed bend remains recorded.

## Run on codiserver

Save `DanceMotion-Step46-Lower-Body-Motion.zip` in `~/Downloads/`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step46-Lower-Body-Motion.zip"
test ! -L tools
mkdir tools/mujoco_step46

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step46-Lower-Body-Motion.zip" \
  tools/mujoco_step46

bash tools/mujoco_step46/run.sh \
  2>&1 | tee data/mujoco_step46_setup.log
SH
```

Reuse `tools/mujoco_step34/.venv/bin/python` and its pinned MuJoCo 3.14.0. The
package installs no dependency, uses no network, renders nothing and trains no
model. Tool and output directories must be unused. Keep older runs intact; do
not rerun historical installers or modify sources concurrently.

## One modest lower-body phrase

| Simulation time | Desired movement |
|---|---|
| 0–1 s | Neutral; settle under gravity |
| 1–4 s | Bend both legs smoothly |
| 4–6 s | Hold the shallow bend |
| 6–9 s | Rise smoothly |
| 9–12 s | Neutral; final recovery measured at 11–12 s |

Each hip rotates +15 degrees about its local +X, each knee bends 30 degrees about
its existing local -X hinge axis, and each ankle rotates +15 degrees about its
local +X hinge axis. Hence the desired foot's net pitch is zero. These are the
prototype's mechanical joint coordinates, not clinically calibrated human angles.
Quintic interpolation has zero first/second derivatives at joins. Maximum knee
reference speed is 18.75 deg/s; hip/ankle reference speed is 9.375 deg/s.

The current rig's thigh/shank lengths are 0.42/0.43 m. At the deepest reference
pose, geometry therefore predicts a pelvis descent of about **28.963 mm**, with
about **2.588 mm forward shift**. These are derived target values, not a claim
that the physical controller already achieves them.

## Reference placement versus physical movement

Holding the root at its original height while bending these legs would lift the
feet in the reference pose. Moving only the knees would also tilt the feet. The
reference must instead describe a mutually consistent hip/knee/ankle configuration
and intended stationary feet.

The existing named-joint timeline now accepts an explicit `anchor_frames` set at
binding. The eight ankle/hindfoot/forefoot/toe frame origins retain their initial
world positions. At each requested reference time, **one root translation must
satisfy every anchor**. Inconsistent references are rejected, not averaged or
repaired by changing joints. Empty anchors retain the initial root target, as in
all preceding upper-body references.

The full reference descriptor records its anchor coordinates and semantics in
`root_placement`. The internal joint-track schema and the scalar evaluator are
unchanged. This is an articulated-pose/world-placement boundary, not another
controller or parallel simulation path.

**Only the desired pose receives this placement.** The free physical root still
has no motor; the existing actuator probe checks that arbitrary free-root target
translation does not change internal commands. No actual pose or velocity is set
after trial initialization. The physical pelvis's descent, sway, any foot motion
and any failure emerge from MuJoCo. Nothing is snapped to the floor or fixed to
the ground. Initial 1 mm sole clearance and settling remain the earlier procedure.

### One shared source update

Back up and replace only:

```text
tools/mujoco_step44/joint_timeline.py
```

Its desired-geometry audit previously asserted that *all lower-body world points*
remain stationary—an upper-body-specific assumption. It now reports their motion
and checks explicitly declared reference anchors instead, while retaining the
same floor and independent capsule-clearance checks. Actual physical scoring is
not loosened. Historical upper-body references still leave their lower-body target
positions unchanged and are regression-tested without changing existing tests.

The update uses the existing guarded publication helper. Exact backups go under
`data/source_backups/step46-reference-placement-<timestamp>/`. A source manifest
records before/after hashes. Earlier reports remain immutable. Publication is a
guarded per-file replacement with best-effort rollback, not a filesystem lock.
Repeat installation validates the existing update without another backup.
The package includes a hash-checked snapshot of the previous named-timeline file
under `fixtures/`, used only as a test oracle. It is never used by physical trials.

## Fixed experiment and qualification

| Trial | Duration | Rate |
|---|---:|---:|
| upper_reference_1000hz | 14 s | 1,000 Hz |
| bend_rise_1000hz | 12 s | 1,000 Hz |
| bend_rise_2000hz | 12 s | 2,000 Hz |

The first trial repeats Step 45's accepted **left-leading combined arm/torso**
reference. All 1,401 canonical states, positions/orientations, shared tracking
metrics, final center of mass and minimum self-gap must reproduce before the leg
trials begin. The two leg trials each have 1,201 canonical samples when completed.
Maximum trial integration budget is **50,000 steps**, not an adaptive search.

Before simulation, nine native kinematic controls check the new reference against
the compiled body, foot-frame positions and sole landmarks. These use temporary
engine data and perform zero integration steps; they do not prove balance.

Both new physical trials must pass every existing named-joint requirement:
signed holds for all six commanded joints, per-joint and per-phase tracking,
neutral uncommanded joints, bounded tilt/height loss, soft joint-limit excursions,
floor/self-contact penetration, material foot drift, feet-only aggregate support,
limited torque saturation, return to neutral and final settling. Numerical limits
are unchanged: 5-degree RMS tracking, 15-degree worst joint error, 10-degree root
tilt, 0.1 m height loss, 1-degree joint-limit excursion, 5 mm penetration, and
20 mm XY material-foot drift, among the inherited checks.

Additional lower-body observations cover **every recorded native integration
state** (not only the 100 Hz canonical output):

* Pelvis height above the average ankle must decrease by at least 75% of the
  geometrically intended bend depth during the 4–6 s hold, relative to 0.5–1 s.
  Whole-body translation alone cannot satisfy this relative-height measurement.
* That relative height tracks the ideal reference within 10 mm RMS in **every
  phase**, and returns within 5 mm of the settled reference during 11–12 s.
* Four unchanged mechanical sole material landmarks—heel and forefoot on each
  side—must remain between -5 and +5 mm of the floor after initial settling.
* Each foot's orientation must stay within 3 degrees of its settled orientation.

The original scorer also requires actual joint bending: a rigid body merely
lowering cannot pass. Conversely, correct joint angles with feet floating above
the floor cannot pass the new landmark check. Additional geometric measurements
cross-check the existing native XY foot-drift summary.

These are predeclared engineering limits, not human biomechanics or label-accuracy
claims. They do not make surface penetration disappear. Near-floor foot geometry
and aggregate support **do not measure the load borne by each foot**. There is no
new per-foot force-sharing or center-of-pressure claim.

## Progress and outcomes

Expected milestones:

```text
STEP46_PREFLIGHT_PASS
STEP46_REFERENCE_PLACEMENT_INSTALLED
STEP46_MODEL_BOUND ...
MUJOCO_ACTUATION_VERIFIED ...
LOWER_BODY_REFERENCE_NATIVE_VERIFIED cases=9 simulation_steps=0
STEP46_SUPPORT_CONSISTENT_TARGET_VERIFIED
STEP46_UPPER_BODY_BASELINE_REPRODUCED
STEP46_RUN bend_rise_1000hz ...
STEP46_RUN bend_rise_2000hz ...
LOWER_BODY_MOTION_EXPERIMENT_COMPLETE
```

The inherited `STEP36_TRIAL`/`STEP36_PROGRESS` messages are expected. The same
existing runner integrates each continuous trial. Progress times are simulated
time, not wall-clock estimates. After completion, the outcome is either
`BOUNDED_LOWER_BODY_MOTION_ESTABLISHED` or `LOWER_BODY_MOTION_NOT_ESTABLISHED`.
Both outcomes preserve replayable recordings. A fall stops that trial at the
existing cutoff and remains a failed outcome; the other declared leg trial still
runs unless execution integrity fails. No gain search, resetting or silent
reduction of the requested motion occurs.

## Replay after the completion marker

```bash
cd ~/Projects/DanceMotion

tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step36/replay.py \
  --output-name mujoco_step46 \
  --trial bend_rise_1000hz \
  --speed 0.5
```

Observe the knees moving forward, shallow pelvis lowering/rising, both feet near
the floor, upper-body response, and return to standing. The reference descent is
only about three centimeters; this is deliberately not a deep squat. Inspect the
mechanical body from the side when useful. Actual motion is replayed; this is not
another simulation. Loop restarts are not events within a trial. The per-trial
viewer label remains `BOUNDED_JOINT_MOTION_ESTABLISHED` or its generic failure,
including all supplemental lower-body gates.

## Evidence and recovery

Return terminal output and:

```text
data/mujoco_step46/report.json
data/mujoco_step46/target_geometry.json
data/mujoco_step46/lower_body_probe.json
```

Describe what the replay looked like. Keep dense and canonical recordings locally.
On a stop, send `data/mujoco_step46_setup.log` and
`data/mujoco_step46/failure.json` when present. A failure before output creation
cannot write that sidecar. Keep partial outputs and old results intact. Do not
attempt replay before the experiment-completion marker.

## Validation boundary

The accompanying validation record distinguishes new constructed tests, inherited
regressions, exact installation/preservation checks and native execution. Tests
on artificial traces do not establish that this controller can bend and rise.
The assistant workspace could not retrieve the pinned MuJoCo binary; native
compilation, integration and GUI replay are not pre-established here. Codiserver
supplies the physical acceptance result.

Only dependency reconstruction is performed in the assistant's working copy.
The Step 45 combined canonical baseline remains on codiserver and is required,
hash-checked and compared there. It is not manufactured from summary metrics.

Primary inherited API documentation:
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
`mj_step` advances physical state; `mj_kinematics` is used only in the separate
zero-step mapping probe. No new dynamics or state-correction path is introduced.
