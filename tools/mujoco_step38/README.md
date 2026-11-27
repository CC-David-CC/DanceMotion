# DanceMotion Step 38 — first moving-target physical experiment

## Observable result

One mannequin tries to bend both elbows, lift its arms, and return to rest under
joint torque control. It uses the visually accepted `tau5ms` contact candidate.
The desired lower-body posture remains flat-footed, but actual legs, root, and
feet remain free. There are no welded feet, pelvis motor, external supports,
per-step pose/velocity resets, model learning, gain retuning, or Blender edits.

This is the next experiment after the 5 ms passive/standing replay was visually
accepted. It does not claim in advance that the controller can perform the motion.

## Run on codiserver

Save `DanceMotion-Step38-Moving-Target.zip` in `~/Downloads/` and run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test ! -L tools
mkdir tools/mujoco_step38

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step38-Moving-Target.zip" \
  tools/mujoco_step38

bash tools/mujoco_step38/run.sh \
  2>&1 | tee data/mujoco_step38_setup.log
SH
```

The tool and output directories must be unused. This reuses
`tools/mujoco_step34/.venv/bin/python` and its pinned MuJoCo 3.14.0; there is no
package download, environment replacement, or GPU workload. Do not reinstall
Steps 34–37B or delete their outputs.

## The 12-second desired phrase

| Time | Desired action |
|---|---|
| 0–1 s | Neutral starting posture; settle under physics. |
| 1–3 s | Bend both elbows from 0 to 30 degrees. |
| 3–5 s | Lift shoulders laterally from 0 to 20 degrees; retain elbow bend. |
| 5–6 s | Hold the raised-arm target. |
| 6–8 s | Lower shoulders to their original targets. |
| 8–10 s | Straighten elbows to the starting targets. |
| 10–12 s | Remain at the original target; measure recovery. |

These are changes relative to the prototype's rest joint frames, not a claim
about clinical anatomical angles. Interpolation is quintic smoothstep with zero
first/second derivatives at joins. Maximum commanded scalar speeds are 18.75
deg/s at the shoulders and 28.125 deg/s at the elbows. No torso turn, heel lift,
stepping, or added motion from the eight-second Step 33 phrase is included.

The reference is an ordinary canonical body pose evaluated as a function of
seconds, then encoded through the accepted named-joint mapping. It sees time
only, not the live physics state. There is one authoritative body definition.

## Deliberate architecture change

The existing runner accepted a constant target array. It now has one timed
reference boundary: a constant array is frozen at entry; a reference function
is sampled at the integration timestamp. Both go through the exact same control
law, motor audit, contact observer, integrator, trace recorder, and canonical
state decoder. There is no separate moving-arm simulation loop.

Only two existing files are backed up and replaced:

- `tools/mujoco_step36/experiment.py`: validate/sample targets and record
  `target_qpos` separately from actual `qpos`; constant holds retain their tests.
- `tools/mujoco_step36/replay.py`: permit labels present in a completed report
  and display completed moving-target experiments, including unsuccessful ones.

The controller (`posture_control.py`), its gains and torque limits, contact
observer, physical profile, geometry, and existing test files are unchanged.
Backups are under `data/source_backups/step38-timed-reference-<timestamp>/`.
Installation uses guarded per-file replacement and best-effort rollback, not a
multi-file filesystem transaction. Do not edit concurrently. A later edit is
preserved rather than overwritten during rollback.

The old evidence records its original code hashes. `runner_manifest.json`
explicitly records the two-file code transition. New execution checks that
transition and all unchanged code against the Step 37B receipt; it does not
rewrite the older receipt or claim its hashes describe new code. The older
contact-study source-version check is intentionally strict, so rerunning that
old study on a later runner is not the procedure for this step.

## Model selection and invariants

Read the actual `data/mujoco_step37b_tau5ms/actuated_model.xml` and require its
hash to match the passing 5 ms candidate in `data/mujoco_step37b/report.json`.
No candidate is silently regenerated or substituted. The normal self-contact
response remains 5 ms, its explicit tangential response remains 10 ms, all 609
self-pairs and 57 assembly exclusions remain the same, and floor law is unchanged.
The selected model is copied into the new recording, not promoted over old files.

Compiled invariants check the same mass/inertia arrays, joint structure, geometry,
motor routing, torque limits, and contact settings. A native 144-case actuation
probe plus the six enabled/disabled/re-enabled cases precede trials.

Controller change: none. It is the accepted position-error servo with damping
on **actual** joint velocity and bounded internal bias feedforward. No desired
velocity or acceleration feedforward is introduced. Slow-target tracking lag is
measured rather than hidden by a new controller. The free root receives no motor
term, even though the canonical reference contains a root pose.

## Experiment order and budget

1. Repeat the original four-second, 1,000 Hz static hold on the 5 ms model through
   the extended runner. Its holding verdict, final COM (0.1 mm comparison budget),
   and minimum self-gap (0.05 mm comparison budget) must reproduce the accepted
   summary before moving trials start. These are reproducibility checks, not new
   physical acceptance thresholds.
2. Attempt the 12-second reference at 1,000 Hz.
3. Attempt the identical reference at 2,000 Hz without retuning.

Maximum total integration count: 40,000. A fall stops that trial at the inherited
height/tilt cutoff, preserves its final state, and remains an unsuccessful motion
outcome. It does not silently restart the character. The other declared motion
trial still runs unless execution integrity fails.

## What gets checked

Desired-reference geometry is checked at 100 Hz against 265 enabled capsule/
sphere pairs and proxy floor height; lower-joint positions must remain unchanged.
This is not continuous-time or complete mesh collision certification.

Actual contact observation remains at every integration state for 609 declared
self-pairs, with independent capsule checks on the 100 Hz canonical recording.
The dense trace now stores actual and desired qpos separately. A postpass
regenerates each target from its timestamp and independently recomputes geodesic
joint errors without integrating or modifying state.

Motion success cannot be obtained simply by standing still or by ending in a
good pose after a bad trajectory. Each commanded shoulder and elbow must reach
at least 75% of its intended peak during the 5–6 second interval. Each must have
at most 5 degrees RMS error during 1–10 s and during final recovery. The whole
recording must respect 15 degrees worst joint error, 10 degrees root tilt, 0.1 m
root-height loss, 1 degree joint-limit excursion, 5 mm ground/self-contact
penetration, 20 mm material foot drift, feet-only support, and at most 5% aggregate
actuator saturation. Floor contact must remain present after initial settling.
Final quietness and floor-load criteria apply only to the final stationary
second, not to every instant of intentional movement. The old numeric holding
limits are not loosened; their domains are explicit in `plan.json`.

These are engineering test criteria, not validated anatomical accuracy. A
successful reference is only evidence for this reference and model.

## Progress, outcomes, and replay

Expected progress:

```text
STEP38_PREFLIGHT_PASS
STEP38_TIMED_REFERENCE_RUNNER_INSTALLED
STEP38_BIND_ACCEPTED_5MS_CHECKPOINT
STEP38_MODEL_BOUND ...
MUJOCO_ACTUATION_VERIFIED ...
STEP38_REFERENCE_GEOMETRY_CHECKED ...
STEP38_STATIC_REFERENCE_REPRODUCED
STEP38_RUN arm_motion_1000hz
STEP36_PROGRESS ...
STEP38_RUN arm_motion_2000hz
...
MOVING_TARGET_EXPERIMENT_COMPLETE
```

The `STEP36_TRIAL`/`STEP36_PROGRESS` lines come from the reused runner.
A completed experiment ends with either:

```text
BOUNDED_ARM_MOTION_ESTABLISHED
```

or:

```text
ARM_MOTION_NOT_ESTABLISHED
```

Both yield an interpretable report and replayable recordings. An execution
error instead prints `STEP38_STOP` and keeps `failure.json` and partial recordings
when the output directory has already been created. Do not attempt replay without
an experiment-completion marker.

After completion, watch the first moving trial:

```bash
cd ~/Projects/DanceMotion

tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step36/replay.py \
  --output-name mujoco_step38 \
  --trial arm_motion_1000hz \
  --speed 0.5
```

The viewer displays the actual recorded mechanical body, not a new simulation,
not the ideal target, and not Blender appearance. It repeats with a playback
reset between loops. Close the viewer to finish. The model title may still say
“posture probe”: its accepted XML bytes and hash are intentionally unchanged.

## Return evidence

Return terminal output and `data/mujoco_step38/report.json` plus
`data/mujoco_step38/target_geometry.json`. Describe the actual arm motion, feet,
body sway, and any visible intersection. Keep dense compressed traces locally
unless requested. On an execution stop, return `data/mujoco_step38_setup.log`
and `data/mujoco_step38/failure.json` when present.

Main outputs are fresh under `data/mujoco_step38/`: the plan, selected model,
selection receipt, reference, reference-geometry audit, actuation report, static
baseline comparison, trial evaluations, actual canonical traces, dense native
traces with targets, and final report. Existing data and scenes remain untouched.

## Validation boundary

See the accompanying validation JSON and test evidence. Contract, geometry, and
artificial-array tests do not claim native dynamics. The pinned MuJoCo wheel was
not obtainable in the assistant workspace. Native compilation, all trials,
GUI replay, and real-world validity are **not** pre-established by this package.
The next operator run supplies native evidence, including any failed outcome.

## Primary API reference

MuJoCo 3.14 function documentation distinguishes `mj_step` (advance physical
state), `mj_forward` (refresh without integrating), and quaternion-aware
`mj_differentiatePos` (position difference in tangent coordinates):
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html

## Remaining limitations

Inherited engineering masses and broad joint ranges are uncalibrated. Assembly
collision exclusions, approximate sole surfaces, soft-contact penetration, and
lack of multi-person physics remain. There is no general balance planner,
perturbation recovery guarantee, human motion capture, biomechanical validation,
full dance, appearance work, Blender export, labeled video capture, or training
in this step. The next visual bridge should consume **actual** simulated states,
never replace them with targets or silently lift feet out of the floor.
