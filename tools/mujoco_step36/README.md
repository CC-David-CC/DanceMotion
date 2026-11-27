# DanceMotion Step 36 — bounded actuation and a posture-hold experiment

## Why this follows Step 35

Step 35 established an unpowered floor-contact experiment for one engineering
mannequin. It did not establish standing, balance, human mass properties, or
controlled dance. This step adds bounded INTERNAL joint torque channels to the
same mechanical model and measures a stationary posture hold. It does not
replace the accepted Blender scene, authored choreography, or physical profile.

The native actuator test is a correctness gate. Standing is a separate measured
outcome, and can fail. Never reinterpret experiment completion as standing success.

## Run from the existing project

Save the ZIP in Downloads. Do not reinstall MuJoCo or rerun Steps 34/35.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test ! -L tools
mkdir tools/mujoco_step36
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step36-Posture-Probe.zip" \
  tools/mujoco_step36

bash tools/mujoco_step36/run.sh \
  2>&1 | tee data/mujoco_step36_setup.log
SH
```

This reuses `tools/mujoco_step34/.venv/bin/python`, pinned to the already accepted
MuJoCo 3.14.0. No downloads, installations, GPU allocation, Blender invocation,
training, or existing-source replacement occur. The tool directory and output
directory must be fresh. Do not edit source/inputs concurrently. Preserve failed
runs; do not delete outputs just to obtain a success-looking result.

## Physical authority

The package reads and hashes the accepted Step 34/35 adapters, source clip,
inspection receipt, pose-bridge receipt, ground-probe receipt, physical-model
XML, physical-profile sidecar, mass table, and both drop traces. It checks the
physical XML against the unchanged Step 35 generator.

It preserves the 70 kg geometry-derived mass model, 32 named frames, 41 velocity
degrees of freedom, hinges/ball joints/fixed frames, passive joint damping,
collision proxies, friction, soft contacts, ground-only collision scope, and
solver configuration. The actuated XML adds only the explicit actuators and
scope metadata. The 0.5 ms trial changes timestep explicitly, not contact tuning.

The compiler's body and joint arrays, inertias, geom transforms/contact settings,
and solver settings are compared against a freshly compiled accepted base model.
The physical profile is still an engineering mannequin, NOT human biomechanics.
The earlier 24.06 mm corresponding-vertex discrepancy at the flexible shoe seam
has not been repaired or hidden. No Blender geometry is shifted to compensate.

## Controller

There are 35 scalar torque channels: three child-frame axes for each of the
nine ball joints, and one for each of eight hinges. The free pelvis has no
actuator. The 14 fixed frames remain fixed exactly as in Step 35; no new world
constraint or support is introduced.

For internal channel i:

    e = quaternion-aware difference(current qpos, desired qpos)
    command_i = kp_i * e_i + qfrc_bias_i
    applied_torque_i = clamp(command_i - kd_i * joint_velocity_i, -limit_i, limit_i)

`mj_differentiatePos` computes the quaternion-aware tangent-space error. We never
subtract raw quaternion components or servo three independent Euler angles.
Model-based bias feedforward is delivered through INTERNAL actuators only. The
free-root bias wrench is discarded. This is not whole-body gravity cancellation.

The proportional/feedforward command is updated every integration step. The
velocity term is native affine actuator bias, so `implicitfast` can account for
its damping. Output torque, including that damping, is bounded by MJCF
`forcerange`. Limits are PER AXIS; a ball's vector norm may reach sqrt(3) times
its scalar limit. The first native gate tests the actual torque routing and
clipping, rather than trusting comments or actuator names.

| Joint group | kp (Nm/rad) | kd (Nm s/rad) | Per-axis limit (Nm) |
|---|---:|---:|---:|
| Lumbar/thoracic | 600 | 40 | 120 |
| Neck | 80 | 6 | 25 |
| Shoulder | 160 | 12 | 80 |
| Elbow | 100 | 8 | 50 |
| Wrist | 35 | 2 | 15 |
| Hip | 800 | 60 | 250 |
| Knee | 800 | 45 | 200 |
| Ankle | 500 | 35 | 120 |
| MTP | 60 | 4 | 25 |

These are experimental design parameters, not measured muscle strengths or a
motor calibration. No gains are tuned automatically in this run. There is no
COM/support-polygon feedback, footstep planner, learned policy, or moving dance
target. The stationary target is the initial internal pose of the accepted clip.

Only initialization assigns a simulation pose/velocity. `mj_step` subsequently
advances the state. Telemetry forward calls are checked not to modify qpos,
qvel, or time. No mocap root, welded foot, root servo, `qfrc_applied`, or
`xfrc_applied` support is permitted. Replay, separately, assigns RECORDED states
for display and never steps physics.

## Native gate and five trials

Before rollouts, 144 native cases test signed axis routing at two joint
orientations, saturation with nonzero velocity, equivalent quaternion signs,
and independence from a nonsensical free-root target. A deliberately corrupted
root transmission must be rejected. Canonical positions/orientations and proxy
support are checked at the two probe poses; Step 35 remains the full source-pose
physical-profile qualification.

| Trial | Duration of simulated time | Configuration |
|---|---:|---|
| powered_no_contact | 0.30 s | Actuators on; contacts disabled; COM must still fall under gravity |
| passive_1000hz | Up to 4 s | All actuator effects disabled; same mechanics and initial pose |
| hold_1000hz | Up to 4 s | Stationary internal pose servo, 1 ms timestep |
| hold_2000hz | Up to 4 s | Identical servo, 0.5 ms timestep |
| tilt_forward_1000hz | Up to 4 s | Same target, initially 2 degrees forward, 1 ms timestep |

The sole is initialized 1 mm above the floor. A tilted start is translated ONLY
at initialization to maintain that declared clearance. That is a specified
initial condition, not per-frame correction. A trial ends early when pelvis
height drops below 0.55 m or pelvis tilt exceeds 60 degrees; the fall and partial
trajectory are retained. The maximum rollout total is 20,300 integration steps.

Powered/no-contact is a negative support control. Its COM is compared against
the discrete gravity-only trajectory, with a 5 mm position / 0.05 m/s velocity
budget for numerical coupling during internally powered motion. This is not the
near-exact rigid-translation freefall check used in Step 35. An unexpected
support force, invalid native torque map, engine warning or nonfinite state
stops the experiment and preserves partial evidence.

## Standing criteria, frozen before native execution

A nominal hold must complete all 4 s. Last-second quantities must satisfy:

- pelvis height loss <= 0.10 m and tilt <= 10 degrees;
- per-joint angular error RMS <= 5 degrees and worst joint <= 15 degrees;
- COM speed RMS <= 0.05 m/s;
- mean vertical floor force between 85% and 115% of model weight;
- fewer than or equal to 5% of channel-samples at torque saturation.

Over the trial, joint-limit excess must stay <= 1 degree, the minimum contact
distance must stay >= -5 mm, and no nonsole geometry may exert >1 N normal floor
force. After the first half-second, four fixed sole-material landmarks must not
drift more than 20 mm horizontally from their positions at that time. These are
sampled physical-proxy landmarks, not a changing contact-minimum vertex.

Soft numerical limit/contact violation is measured; decoded output is not
clamped to make an apparently legal state. These criteria are engineering
budgets, NOT biomechanical or training-label accuracy certificates.

Both nominal timestep runs must pass for `BOUNDED_POSTURE_HOLD_ESTABLISHED`.
The initial-tilt result is reported separately, not silently folded into a claim
of general balance. Even if all three pass, this proves only the stated brief
experiments. Failed hold criteria produce `STANDING_NOT_ESTABLISHED`; they do not
cause the program to remove the failed trace or lower a threshold.

## Reading output

Progress is flushed at each simulated second; it is not a wall-clock promise.

```text
STEP36_CONTRACT_TESTS
STEP36_ACTUATED_MODEL_COMPILED
MUJOCO_ACTUATION_VERIFIED
STEP36_TRIAL ...
STEP36_PROGRESS ...
STEP36_TRIAL_RECORDED ...
POSTURE_HOLD_EXPERIMENT_COMPLETE
BOUNDED_POSTURE_HOLD_ESTABLISHED
```

The last line may instead be `STANDING_NOT_ESTABLISHED`. This is a valid
experimental result requiring inspection, not permission to say the mannequin
can stand. Fatal engine/contract errors produce `STEP36_STOP` and `failure.json`.

`data/mujoco_step36/` contains the actuated model, controller profile, native
actuation receipt, per-trial summaries, dense compressed state/control/force
traces, sampled canonical-state traces, and the final report. Dense traces
include every integration state and terminal state. Canonical traces sample
100 Hz plus the terminal state using the accepted Step 35 decoder. They are not
Blender scene files or training data. No discrepancy is visually repaired.

Each force sample corresponds to the recorded state and the newly computed
command held for the following step. The impulse residual is diagnostic,
not a momentum-conservation acceptance certificate. All old input bytes must
remain unchanged before the final receipt is written.

## Replay after the experiment completes

```bash
cd ~/Projects/DanceMotion
tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step36/replay.py --trial hold_1000hz
```

Close the viewer, then compare the passive trial:

```bash
tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step36/replay.py --trial passive_1000hz
```

The viewer validates model and trace hashes and prints the recorded hold verdict.
It displays the collision model, not Blender's room/appearance. It performs no
new integration, saving, or root correction. Other explicit trial names are
`hold_2000hz`, `tilt_forward_1000hz`, and `powered_no_contact`; `--speed 0.5`
slows the recorded timeline. A fall remains a fall in replay.

## Return evidence

Return terminal output plus `data/mujoco_step36/report.json`,
`controller_profile.json`, and `actuation_report.json`. Keep the compressed
traces locally until a specific one is requested. On a stop, return
`data/mujoco_step36_setup.log` and `data/mujoco_step36/failure.json` when present.
No screenshot or rerun of previous installers is required to provide those files.

## Evidence at delivery

Native MuJoCo compilation, force routing, stepping, and GUI replay have NOT been
executed in the assistant environment. MuJoCo was unavailable and package retrieval
failed. Standard-library contracts and a few control-flow tests with a deliberately
artificial engine double are not native simulation evidence. The validation JSON
and logs state the exact tests executed. Your run is the native acceptance step.

## Primary documentation checked

- MuJoCo 3.14 XML, joint gear frames, affine bias and force limits:
  https://mujoco.readthedocs.io/en/3.14.0/XMLreference.html
- Quaternion-aware position differences and forward/stepping interfaces:
  https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
- Velocity-dependent force derivatives and implicit integration:
  https://mujoco.readthedocs.io/en/stable/computation/
