# DanceMotion Step 43 — continuous arm coordination

## Goal and accepted starting point

Step 42's separate left-only and right-only movements passed their numerical
criteria and were visually accepted by the operator. This step asks whether the
same controller can follow **independently timed, overlapping arm movements in
one continuous simulation**, not whether one successful clip can be spliced to
another.

The two experimental schedules are left-leading and right-leading, each at
1,000 Hz and 2,000 Hz. A repeated accepted symmetric baseline runs first. The
mechanical XML, 5 ms self-contact response, floor properties, inertia, joint
limits, controller gains, torque limits, and integration/recording loop remain
unchanged. No root actuator, welded feet, external support, pose overwrite,
velocity reset, gain search, automatic simplification, rendering, or training is
introduced.

## Run

Save `DanceMotion-Step43-Continuous-Coordination.zip` in `~/Downloads/`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step43-Continuous-Coordination.zip"
test ! -L tools
mkdir tools/mujoco_step43

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step43-Continuous-Coordination.zip" \
  tools/mujoco_step43

bash tools/mujoco_step43/run.sh \
  2>&1 | tee data/mujoco_step43_setup.log
SH
```

Use codiserver and the existing `tools/mujoco_step34/.venv/bin/python`, with the
accepted MuJoCo 3.14.0. This performs no dependency installation or network access.
The tool and output directories must be unused. Do not delete earlier results or
rerun the old installers. This step does not touch the camera pipeline or Blender.

## One curve, an independent start time for each arm

Each arm retains the accepted local phrase, including its 20-degree shoulder and
30-degree elbow amplitudes, quintic interpolation, and maximum scalar speeds
(18.75 degrees/s at the shoulder and 28.125 degrees/s at the elbow).

The leading arm has start offset 0 seconds; the other has offset 2 seconds. Its
curve is evaluated at `max(0, global_time - offset)`. This delays the reference;
it does not slow it, restart the body, or copy a previously recorded trajectory.
Every target is evaluated on the same global simulation clock.

For the **left-leading** case:

| Global time | Left-arm target | Right-arm target |
|---|---|---|
| 0–1 s | Neutral; initial settling | Neutral |
| 1–3 s | Elbow bends to 30 degrees | Neutral |
| 3–5 s | Shoulder rises to 20 degrees | Elbow bends to 30 degrees |
| 5–6 s | Hold raised target | Shoulder starts rising |
| 6–7 s | Shoulder starts lowering | Shoulder continues rising |
| 7–8 s | Shoulder continues lowering | Hold raised target |
| 8–10 s | Elbow straightens | Shoulder lowers |
| 10–12 s | Neutral target | Elbow straightens |
| 12–14 s | Neutral target; final recovery | Neutral target; final recovery |

The right-leading case swaps arm start times. It is a **separate simulation**, not
mirrored playback. The local wrist, torso, neck, and lower-body targets stay
neutral. Actual limbs and pelvis remain free to respond through physical forces.
Neutral targets are not world-space locks. Prototype angles are not clinical
anatomical measurements.

The two arms both move after the first begins. The important new interval is
7–8 seconds: one shoulder is lowering while the other is commanded to remain
raised. There is no initialization or state reset at that boundary.

## Fixed experimental plan

| Trial label | Reference | Rate | Duration |
|---|---|---:|---:|
| `symmetric_reference_1000hz` | Accepted simultaneous-arm reference | 1,000 Hz | 12 s |
| `left_lead_1000hz` | Left first, right offset +2 s | 1,000 Hz | 14 s |
| `left_lead_2000hz` | Same left-leading schedule | 2,000 Hz | 14 s |
| `right_lead_1000hz` | Right first, left offset +2 s | 1,000 Hz | 14 s |
| `right_lead_2000hz` | Same right-leading schedule | 2,000 Hz | 14 s |

Maximum planned physical integration count: **96,000**. The inherited actuator
probes refresh native calculations without advancing physics and are accounted
for separately. Each trial has one initialization and one continuous invocation
of the existing integration runner. Different trials initialize separately, as
required for controlled comparisons.

A fall ends that trial at the inherited cutoff and remains a failed recorded
outcome. Later planned trials still run unless execution integrity fails. There
is no automatic retuning, parameter search, or selection of only successful sides.

## Architecture and changed files

The former reference helper supported arm participation but a shared phase clock;
the scorer also assumed that all moving arms reached their peak simultaneously.
The update assigns an explicit start offset to each selected arm. Zero-offset
bilateral and unilateral references use exactly the same evaluation code and
retain their earlier desired poses. There is no special alternating-arm branch.

Reference metadata now uses `dancemotion.scheduled_arm_reference.v3`. Participation,
per-arm start times, overall duration, per-joint tracking/peak windows, final
recovery window, and phase intervals are derived consistently. A supplied
specification must equal the regenerated specification; arbitrary window edits
cannot conceal a failed phase. The helper's bounded offset domain is 0–60 seconds,
but **this experiment tests only the 0/2-second recipes**, not that entire domain.

Only these existing files are backed up and replaced:

```text
tools/mujoco_step38/arm_reference.py
tools/mujoco_step38/motion_measurements.py
tools/mujoco_step42/asymmetric_study.py
```

The third replacement changes only the shared canonical recording reader's
sample-count assumption: it derives 100 Hz coverage from the recorded duration
instead of requiring 1,201 states for every possible clip. It still checks the
entire clock, full joint/quaternion coverage, identity, endpoints, and digest.
The original 12-second baseline remains 1,201 states; each completed new
14-second trial has **1,401 saved canonical states**.

The original physics runner, controller, replay, model files, existing tests,
canonical body geometry, and capture modules are unchanged. No state transition
is implemented in a second integration loop.

`schedule_manifest.json` records the accepted Step 42 report hash and exact
before/after source hashes. It does not rewrite historical receipts. Preflight
runs the three unchanged Step 38/42 suites with candidate helpers staged in a
temporary directory, followed by the new schedule tests. The prior checkpoint
is checked before source publication. Source backups go under
`data/source_backups/step43-arm-schedule-<timestamp>/`.

Publication is guarded per-file replacement with best-effort rollback, not a
multi-file atomic transaction. Do not run concurrent source edits or writers. A
later user edit is preserved during rollback. Repeating the installer validates
its installed bytes and the checkpoint without creating another backup; it does
not rerun a historical source-version test against deliberately upgraded code.
Old experiment commands retain their old source guards and are not the command
for running this new experiment.

## Measurements and success criteria

The numerical Step 38/42 limits remain unchanged: each moving shoulder/elbow must
reach at least 75% of its intended peak, track within 5 degrees RMS, and return
within 5 degrees RMS. The whole trajectory retains the 15-degree worst-joint-error,
10-degree root-tilt, 0.1 m height-loss, 1-degree joint-limit-excursion, 5 mm
floor/self-penetration, 20 mm foot-landmark-drift, feet-only support, and 5%
saturation limits. Floor contact must remain after initial settling. Final
quietness and mean support force are assessed in the last stationary second.
These are experimental engineering criteria, not human or production-label
precision claims.

Each arm is scored in its **own** active and peak windows. In the left-leading
case, the left arm's active window is 1–10 seconds and peak interval 5–6 seconds;
the right arm's are 3–12 seconds and 7–8 seconds. Recovery is assessed at
13–14 seconds, after both targets return to neutral.

One additional coordination criterion supplements the old whole-motion gates:
**each commanded shoulder and elbow must stay within the same 5-degree RMS limit
in every scheduled phase after initial 0.5-second settling**. Those phases are
formed from the union of all arms' curve knots. Coverage is checked against the
actual trace clock. A short poor transition cannot be averaged into a long quiet
interval or hidden by a good final pose. No numeric limit is loosened.

An incomplete trial preserves missing phase coverage as a behavioral failure.
Corrupt/missing measurement fields are integrity errors. Original actuator,
contact-force, body-state, and no-external-force audits remain active. Desired
and actual states are recorded separately; postprocessing regenerates the target
from time and checks it against the stored target, without simulating again.

The symmetric baseline must reproduce all 1,201 original states before new
coordination trials start. The unchanged reproduction budgets are 0.1 mm world
position/final-COM difference, 0.001 degree world-orientation/tracking-metric
difference, and 0.05 mm minimum-gap difference. Both baseline verdicts must pass.

Overall coordination success requires **all four lead-order/timestep trials**
to pass, including phase tracking. Reflection/timestep comparisons are diagnostic
only. They never average, mirror, or repair the actual trajectories. Incomplete
comparisons explicitly distinguish shared available samples from coverage of the
full declared 14-second schedule.

## Progress, outputs, and replay

Expected markers:

```text
STEP43_PREFLIGHT_PASS
STEP43_ARM_SCHEDULE_INSTALLED
STEP43_BIND_ACCEPTED_ASYMMETRIC_CHECKPOINT
STEP43_MODEL_BOUND ...
MUJOCO_ACTUATION_VERIFIED ...
STEP43_REFERENCE_GEOMETRY_AND_MIRROR_VERIFIED
STEP43_RUN symmetric_reference_1000hz ...
STEP43_SYMMETRIC_BASELINE_REPRODUCED
STEP43_RUN left_lead_1000hz ...
...
CONTINUOUS_ARM_COORDINATION_EXPERIMENT_COMPLETE
```

`STEP36_TRIAL` and `STEP36_PROGRESS` are expected because the accepted runner still
performs the simulation. Progress prints simulated seconds, not a wall-clock
runtime prediction. A completed experiment ends with either:

```text
BOUNDED_COORDINATED_ARM_MOTION_ESTABLISHED
```

or:

```text
COORDINATED_ARM_MOTION_NOT_ESTABLISHED
```

Both produce interpretable reports and recordings, including any falls. A native
or integrity error instead prints `STEP43_STOP` and preserves `failure.json` and
partial outputs when available. Do not run replay without a completion marker.

Outputs are new under `data/mujoco_step43/`: the fixed plan, unchanged model copy,
contact policy, actuator probe, desired geometry checks, baseline reproduction,
per-trial evaluations, dense actual/target traces, 100 Hz actual canonical traces,
trajectory diagnostics, and final report. The per-trial `motion_verdict` includes
the additional phase gate, so the unchanged viewer reports the complete verdict.

After completion, run even for a failed behavioral outcome:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
for trial in left_lead_1000hz right_lead_1000hz; do
  printf '\n=== Continuous coordination: %s ===\n' "$trial"
  tools/mujoco_step34/.venv/bin/python \
    tools/mujoco_step36/replay.py \
    --output-name mujoco_step43 --trial "$trial" --speed 0.5
done
SH
```

Close each viewer to advance. Look for the delayed second-arm start, overlapping
motions, one arm lowering while the other stays raised, return to neutral, body
sway, and feet. Canonical left/right are not necessarily the sides of the screen.
This is recorded mechanics, not another simulation. The viewer's loop restart is
a playback reset, not an event inside the continuous recorded phrase.

## Return evidence and limits

Return terminal output, `data/mujoco_step43/report.json`,
`data/mujoco_step43/target_geometry.json`, and your replay observation. Keep dense
traces locally. On an execution stop, return `data/mujoco_step43_setup.log` and
`data/mujoco_step43/failure.json` when present; leave partial outputs intact.

The separate validation report distinguishes tests, artificial engine-interface
checks, and native execution. **The pinned native engine could not be obtained
in the assistant workspace; no new physical Step 43 trial was run there.** The
operator run is the native acceptance test, not a rerun of a pre-established
successful result. Contract tests do not predict balance or tracking success.

This remains one uncalibrated engineering mannequin, one arm curve, and two
start-time schedules. Assembly exclusions, approximate collision soles,
soft-contact penetration, and position-only control remain. There is no general
balance planner, force-conditioned choreography, whole-body dance, stepping,
continuous-time collision certificate, multi-person dynamics, camera export, or
training in this step.

Primary engine interface used by the unchanged runner:
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
`mj_step` advances physical state; quaternion-aware `mj_differentiatePos`
measures target differences. No new engine integration API is introduced.
