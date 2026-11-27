# DanceMotion Step 35 — mechanical mannequin and ground-contact probe

## Accepted input

Step 34 has verified the canonical-to-MuJoCo pose bridge on 1,920 states. This
package reuses its installed MuJoCo 3.14.0 virtual environment and read-only
adapter. It does not change Step 34's unrestricted pose-parity model.

The next acceptance question is narrower than dancing:

> Does a declared reference-shaped mechanical model preserve the accepted poses,
> have consistent geometric mass accounting, fall under gravity, and receive a
> floor reaction without teleporting, being held up, or replaying target poses?

A passive fall is an expected result. Standing and choreography tracking are
separate controller tasks. This is NOT a human biomechanical model.

## Run

Save `DanceMotion-Step35-Ground-Probe.zip` to `~/Downloads/`, then run from the
project root. The new tool directory and output directory must be unused.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test ! -L tools
mkdir tools/mujoco_step35
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step35-Ground-Probe.zip" \
  tools/mujoco_step35

bash tools/mujoco_step35/run.sh \
  2>&1 | tee data/mujoco_step35_setup.log
SH
```

This uses `tools/mujoco_step34/.venv/bin/python`. No installation, environment
replacement, network request, privilege change, Blender call or project-source
replacement occurs. Source files and accepted inputs are checked before/after.
New results go only to `data/mujoco_step35/`; existing outputs are never replaced.
Do not edit the project or run another writer against these output names.

Expected successful completion, only after native checks pass:

```text
STEP35_PHYSICAL_MODEL_COMPILED
STEP35_SOURCE_PROFILE_CHECK ...
STEP35_ZERO_GRAVITY_CONTROL
STEP35_FREEFALL_CONTROL
STEP35_CONTACT_DISABLED_CONTROL
STEP35_UNPOWERED_DROP 1000 Hz ...
STEP35_UNPOWERED_DROP 2000 Hz ...
MUJOCO_GROUND_PROBE_VERIFIED
```

Return `data/mujoco_step35/report.json` and
`data/mujoco_step35/mass_properties.json`, plus terminal output. A failure should
return `data/mujoco_step35_setup.log` and, when written,
`data/mujoco_step35/failure.json`. Keep partial output. Do not rerun the old setup,
change tolerances, or modify the accepted Blender animation to obtain success.

## What changes in the physical profile

The canonical body tree and dimensions remain `make_dancer()`; all 32 named
frames remain present. A physical degree of freedom is not added merely because
a point has an anatomical name.

The bounded mechanical profile has one free root, nine ball joints, eight hinge
joints, and fourteen fixed frames. This produces 51 position coordinates and
41 velocity coordinates, rather than the unrestricted pose probe's 131/99.
Fixed frames include head-on-neck, chest-on-thoracic, hand landmarks, and the
non-MTP intermediate foot frames. They still have canonical positions and
orientations. Unsupported canonical rotations are rejected, not projected away.

The shoulder/wrist/hip and three spinal/neck ball limits, and elbow/knee/ankle/MTP
hinge ranges, are engineering choices, NOT clinically validated anatomical
ranges. The elbow axes match the current procedural rig; the knee axes introduce
one explicit flexion degree of freedom. All 1,920 supplied poses are checked
against this narrower profile. Future choreography outside the profile requires
an explicit physical-model change, not a silent adapter correction.

### Surfaces

The 25 existing active non-foot capsules are used directly. Each foot has two
articulated rigid parts (ankle-driven and MTP-driven), made from SIX convex
sections constructed between adjacent rest-shoe rings. There are twelve foot
collision geoms, not twelve new foot joints. This segmentation preserves the
arch rather than filling it with one whole-foot convex hull.

The source shoe is a flexible mesh; these are rigid collision proxies. On the
accepted source sequence the lowest sole height agrees to rounding precision,
but a corresponding vertex at the flexible MTP seam can differ by about
24.06 mm. That difference is measured and retained. Corresponding-vertex and
minimum-height checks do not certify equality of all surfaces or contact patches.
During the drop, both proxy and reference-render minimum heights are also
sampled and their disagreement is reported. No rendered shoe is repositioned.

### Mass and inertia

There are NO compiler-only `1 kg / 0.01 kg m^2` inertials in the new model.
MuJoCo derives mass and inertia from homogeneous solid capsules/spheres and
convex foot sections, then uniformly scales the total to a **70 kg design load**.

70 kg is an explicit experimental choice, not the user's mass or a measured
human parameter. Overlapping primitive volumes are additive; this is not a
union-volume calculation or a tissue distribution. Because the reference body
is a stick-figure prototype, its geometric mass distribution is not human-like.
The compiled per-body masses, centers of mass and principal inertias are exported
for inspection. This profile qualifies an engine/model connection, not human
balance or human joint loads. A justified human mass/shape profile remains
necessary before biomechanical claims.

### Contact and dynamics scope

Gravity: `(0,0,-9.81) m/s^2`. Floor top: Z=0. Ground friction: declared 0.8 sliding
coefficient. Three-dimensional contacts; Newton solver; `implicitfast` integrator;
passive rotational damping 0.5 N m s/rad; no springs, motors, external supports,
gravity compensation or position overwrite after trial initialization.

Only floor/actor contacts are enabled. Self-contact and multiple-actor contact
are intentionally OUTSIDE this experiment. They must be separately qualified
before uncontrolled falling or interactions are used for dataset production.
Automatic numerical reset is disabled; warnings and nonfinite states stop the
run instead of silently resetting it.

The main passive drop starts 20 mm above the measured collision surface and
runs for 0.30 simulated seconds at each of 1 ms and 0.5 ms timesteps. Other tests
are 0.10 s zero-gravity, 0.10 s unobstructed freefall, and 0.30 s contact-disabled
freefall. The two contact drops total 900 steps; all five trials total **1,400**.
These are simulated durations, not wall-clock execution estimates.

The no-contact control deliberately passes through the floor. That is a
negative control, never a successful grounded trajectory. Freefall is checked
against the independent semi-implicit translational formula and velocity.
Grounded trials must produce positive upward forces and differ from that
control. Declared contact-penetration budget: 10 mm; timestep comparison budget:
20 mm final center-of-mass difference. These numerical experiment thresholds
are not acceptable image/label error budgets and do not weaken the previous
kinematic or Blender geometry checks.

Force/impulse telemetry is retained. The impulse-versus-momentum residual is a
diagnostic, not a claimed independent momentum-conservation acceptance gate.
Two timesteps provide a sensitivity comparison, not a convergence proof.

## Optional visual inspection after native success

```bash
cd ~/Projects/DanceMotion
tools/mujoco_step34/.venv/bin/python \
  tools/mujoco_step35/replay.py
```

This opens MuJoCo's viewer, verifies model/trace hashes and replays the recorded
1 kHz drop at quarter speed, repeating with a short pause. Close the window to
finish. It shows the physical collision model, not Blender's materials or room.
It is DISPLAY of previously integrated states, not another simulation, and
never calls `mj_step` or saves files. Reading recorded qpos for replay is separate
from the simulation loop, which does not overwrite qpos after initialization.
Native GUI performance and visual acceptance remain local operator checks.

## Outputs

- `physical_profile.json`: explicit joints, collision geometry and assumptions.
- `physics_model.xml`: inspectable MuJoCo model; original pose model untouched.
- `mass_properties.json`: compiled body masses, centers and principal inertias.
- `joint_mapping.json`: named native addresses, including fixed canonical frames.
- `drop_1000hz.jsonl`, `drop_2000hz.jsonl`: complete actual dynamic state traces.
- `report.json`: written only after all declared gates pass.
- `failure.json`: best-effort record on failure; never a substitute for a pass.

No Blender animation or training-data export is included. The existing exporter
still expects authored scene recipes; do not mislabel this drop as the accepted
upper-body phrase. A later physical-motion export must declare its own provenance
and carry actual simulated state back through the canonical representation.

## Delivery evidence

See `validation.json` and `pure_tests.log`. Pure tests are NOT native MuJoCo
acceptance. Native MuJoCo installation was attempted in the assistant workspace
but package retrieval failed. Model compilation, integration, collision behavior
and the optional GUI have not been executed there. The operator run above is the
native acceptance step. No physical experiment is claimed to have passed merely
because this package was created.

## Primary references used

- MuJoCo 3.14.0 XML (joint domains, geometry, convex inertia, mass scaling, contacts):
  https://mujoco.readthedocs.io/en/3.14.0/XMLreference.html
- Native stepping and derived-state computation:
  https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
- Contact-frame force conventions:
  https://mujoco.readthedocs.io/en/3.14.0/programming/simulation.html
- Python viewer:
  https://mujoco.readthedocs.io/en/3.14.0/python.html
