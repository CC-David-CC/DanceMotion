# DanceMotion Step 42 — asymmetric arm control

## Question

Can the **unchanged accepted controller** track the previously tested elbow/shoulder
phrase when only one arm is commanded to move? Test the canonical left and right
arms in separate physical simulations, each at two timesteps. This is not a claim
that the new motions already work, nor a new balance controller.

Step 41's synchronized playback was visually accepted. No further capture or
Blender work is part of this experiment.

## Run on codiserver

Save `DanceMotion-Step42-Asymmetric-Control.zip` in `~/Downloads/` and run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step42-Asymmetric-Control.zip"
test ! -L tools
mkdir tools/mujoco_step42

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step42-Asymmetric-Control.zip" \
  tools/mujoco_step42

bash tools/mujoco_step42/run.sh \
  2>&1 | tee data/mujoco_step42_setup.log
SH
```

The new tool and output directories must be unused. The package uses
`tools/mujoco_step34/.venv/bin/python` and the same pinned MuJoCo 3.14.0 engine.
It installs no dependencies and uses no network, new model weights, training,
Blender render, image capture, or animation bake. Keep preceding results intact.

## Controlled variables

The XML bytes are copied from the accepted Step 38 model, checked against its
receipt and the accepted 5 ms contact candidate. Masses, inertias, joints, floor
law, all 609 enabled self-contact pairs and 57 attachment exclusions, internal
actuators, gains, torque limits, and the integration/recording loop are unchanged.
Normal self-contact response stays at 5 ms and tangential response at 10 ms.

The free root has no actuator. There are no welded feet, external forces, live
pose/velocity resets, automatic gain search, or outcome-dependent motion reduction.
Each trial starts with the same neutral initial state and its original 1 mm sole
clearance. Floor alignment is performed only at initialization as in Step 38.
The same 12-second desired curve is used without retiming or amplitude changes.

## References and fixed trial plan

| Trial | Commanded moving arm(s) | Timestep | Planned duration |
|---|---|---:|---:|
| `symmetric_reference_1000hz` | Both | 1 ms | 12 s |
| `left_arm_1000hz` | Left | 1 ms | 12 s |
| `left_arm_2000hz` | Left | 0.5 ms | 12 s |
| `right_arm_1000hz` | Right | 1 ms | 12 s |
| `right_arm_2000hz` | Right | 0.5 ms | 12 s |

Maximum planned integration count: **84,000**. This is a fixed plan, not a search.
Native actuator probes refresh engine calculations without integration; those
are reported separately from the physical trial step count.

| Time | Desired action for each selected arm |
|---|---|
| 0–1 s | Initial neutral posture; settle. |
| 1–3 s | Elbow bends from 0 to 30 degrees. |
| 3–5 s | Shoulder rises laterally from 0 to 20 degrees. |
| 5–6 s | Hold the raised-arm target. |
| 6–8 s | Shoulder returns to its original target. |
| 8–10 s | Elbow returns to its original target. |
| 10–12 s | Original target; final recovery measurement is 11–12 s. |

Angles are relative to the existing prototype's joint frames, not clinical
anatomical measurements. The smoothstep curve and speed bounds are inherited.
Left/right refer to canonical body identity, not sides of the viewer window.

The other arm retains its original **local joint targets and active torque
control**. It is not disabled or locked. Its global position can change with
pelvis/torso sway. Lower-body, torso, neck and wrist targets remain neutral; the
actual body is always free to respond through the physical model.

## Small shared-code extension

The accepted reference helper assumed both arms moved, and the scoring helper
required all four shoulder/elbow joints to reach nonzero peaks. That assumption
cannot describe a one-arm task: asking the resting arm to reach 20/30 degrees
would be a contradictory success condition.

The change is an explicit nonempty selection of arm sides in the **same reference
function**. That selection defines both the moving-joint set and the nonmoving
arm's joint set. The shared scorer measures both sets rather than averaging a
stationary arm or many stationary legs into moving-arm tracking scores.

Backed-up replacements only:

```text
tools/mujoco_step38/arm_reference.py
tools/mujoco_step38/motion_measurements.py
```

No controller, integrator, recorder, replay implementation, installed test,
canonical body, camera, or rendering source is replaced. New reference metadata
uses `dancemotion.slow_arm_reference.v2`; the bilateral default retains exactly
the original desired poses. Prior reports, traces and v1 metadata are not rewritten.
`reference_manifest.json` records the exact before/after hashes of the two files.

Installation stages the helpers and runs the two unchanged Step 38 suites plus
the new reference/recording tests before publication. Backups are placed under
`data/source_backups/step42-reference-scope-<timestamp>/`. Installation uses guarded
per-file replacement and best-effort rollback, **not** a multi-file transaction.
No concurrent source edits/writers are supported. An unexpected later edit is
preserved rather than overwritten during rollback.

Do not rerun the old Step 38 installer: its historical payload is not the new
reference version. This experiment uses the accepted Step 38 results as evidence,
not as files to modify.

## Baseline before asymmetry

The script verifies the current source chain and physical-model hash, then runs
the existing actuation checks. Desired geometry is checked at 100 Hz for each of
three references (both arms, left only, right only): 1,201 samples each, 265 enabled
capsule/sphere pairs, and unchanged lower-joint/floor geometry.

All left/right desired poses must be true geometric mirrors under world-X
reflection with joint names swapped. This includes world orientations, not just
joint centers. It does not assume actual trajectories must match exactly.

The first physical trial reproduces the **entire** previous symmetric motion,
not merely its final pose. Every saved canonical sample is compared with the
accepted recording. Reproduction budgets are fixed before execution: 0.1 mm
position/final-COM difference, 0.001 degree orientation/tracking-metric difference,
and 0.05 mm minimum-gap difference. Both old and new motion verdicts must pass.
A failed reproduction stops before the asymmetric trials and preserves evidence.

## Outcome criteria

The numeric Step 38 limits remain unchanged. Each selected shoulder and elbow
must reach at least 75% of its commanded peak during 5–6 s, track within 5 degrees
RMS during 1–10 s, and return within 5 degrees RMS in the final measurement window.

For a unilateral trial, the **other arm's shoulder, elbow and wrist** are scored
separately against their neutral targets, with the same 5-degree RMS limit over
movement and recovery. It is not expected to reach a nonzero commanded peak.

The existing whole-trajectory gates still cover all controlled internal joints:
15-degree worst tracking error, 10-degree root tilt, 0.1 m pelvis height loss,
1-degree joint-limit excursion, 5 mm floor/self-contact penetration, 20 mm material
foot drift, feet-only external support, and at most 5% actuator saturation. Some
floor contact must remain after initial settling; this is **not** a requirement
that every point on both soles support weight at every instant. Final-second
quietness and average support-force gates remain unchanged.

Native contact/tracking measurements cover every integration state. The independent
capsule audit and recorded world-pose comparisons use the saved 100 Hz samples.
The desired curve is regenerated from time to check recorded target data; actual
states are never replaced with that target.

Each side/timestep receives its own verdict. Overall success requires **all four
unilateral trials** to pass. A fall ends that trial at the inherited cutoff and
remains a failed outcome. Later declared trials still run unless an integrity or
engine error occurs. No failed side is discarded, mirrored from the other side,
retuned, or averaged into a pass.

## Mirror and timestep diagnostics

The report compares independently simulated left and right canonical recordings,
swapping body names and reflecting world X **only for measurement**. It records
maximum/RMS world-joint position differences and maximum orientation differences
at shared original timestamps. It also compares the two timesteps per side and
reports sampled lateral pelvis displacement.

These comparisons are diagnostic, not a new post-hoc equality threshold. A
fall/partial recording has explicit incomplete coverage; its common prefix is
not presented as a complete-trial comparison. Small reflected differences are
not proof of general stability, and matching mirrored failures do not count as
success. Neither recording is edited to resemble the other.

## Progress and outputs

```text
STEP42_REFERENCE_PREFLIGHT_AND_INSTALL
STEP42_PREFLIGHT_PASS
STEP42_REFERENCE_SCOPE_INSTALLED
STEP42_BIND_ACCEPTED_MOVING_CHECKPOINT
STEP42_MODEL_BOUND ...
MUJOCO_ACTUATION_VERIFIED ...
STEP42_REFERENCE_GEOMETRY_AND_MIRROR_VERIFIED
STEP42_RUN symmetric_reference_1000hz ...
STEP36_PROGRESS ...
STEP42_SYMMETRIC_BASELINE_REPRODUCED
STEP42_RUN left_arm_1000hz ...
...
STEP42_RECORDED ...
ASYMMETRIC_ARM_EXPERIMENT_COMPLETE
```

`STEP36_TRIAL`/`STEP36_PROGRESS` are expected: the accepted shared runner still
performs the actual simulation. Progress uses simulated seconds, not a wall-clock
runtime estimate.

The completed experiment ends with either:

```text
BOUNDED_ASYMMETRIC_ARM_MOTION_ESTABLISHED
```

or:

```text
ASYMMETRIC_ARM_MOTION_NOT_ESTABLISHED
```

Both produce complete experiment reports and replayable results, including any
recorded falls. An integrity/engine failure instead prints `STEP42_STOP` and
writes `failure.json` when the output directory has been created. It does not
publish a completion report. Keep the log and partial outputs.

Files under `data/mujoco_step42/` include `plan.json`, `actuated_model.xml`,
`collision_policy.json`, `actuation_report.json`, `target_geometry.json`,
`baseline_reproduction.json`, per-trial summaries/evaluations, separate dense
actual/target traces, canonical actual-state traces, `trajectory_comparisons.json`,
and final `report.json`. Earlier outputs remain unchanged.

## Replay after completion

Run only after `ASYMMETRIC_ARM_EXPERIMENT_COMPLETE`, even when motion was not
established. Close each window to advance to the next recording:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
for trial in left_arm_1000hz right_arm_1000hz; do
  printf '\n=== Asymmetric trial: %s ===\n' "$trial"
  tools/mujoco_step34/.venv/bin/python \
    tools/mujoco_step36/replay.py \
    --output-name mujoco_step42 --trial "$trial" --speed 0.5
done
SH
```

The viewer shows actual recorded mechanics, not the target, and does not simulate
again. A playback restart between loops is not a physical impulse. The inherited
XML window title can still say “posture probe”; its model bytes remain unchanged.

Inspect the selected elbow/shoulder, the nonmoving arm, lateral body sway, soles,
and any contact. Do not begin a Blender export or new camera sequence yet.

Return terminal output, `data/mujoco_step42/report.json`, and
`data/mujoco_step42/target_geometry.json`, plus the replay observation. Dense traces
can stay local. On an execution stop, send `data/mujoco_step42_setup.log` and the
new `failure.json` when present.

## Validation and limits

The separate validation JSON/log archive distinguishes contract tests, tests on
artificial traces, calculations on supplied real canonical data, installation
checks, and native execution. No new MuJoCo experiment has been executed in the
assistant workspace: the pinned engine was unavailable there. Local execution
on codiserver supplies the native outcome; tests do not predict success.

This is one engineering mannequin performing two matched one-arm phrases. It
retains uncalibrated masses, broad joint limits, excluded attachment pairs, rigid
collision-sole approximations and soft-contact behavior. It is not human-tissue
validation, full-body continuous collision certification, learned balance,
walking, dancing in general, multi-person dynamics, or a training dataset.

Relevant primary engine documentation (installed version):
https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
`mj_step` advances physical state; quaternion-aware position differences serve
the inherited controller/scorer. This package adds neither an integrator nor a
separate physical execution path.
