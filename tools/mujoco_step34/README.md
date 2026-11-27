# DanceMotion Step 34 — MuJoCo pose bridge

## Decision and scope

Begin MuJoCo integration now, before appearance expansion or more elaborate
weight-bearing choreography. Do not replace the working Blender scene.

The first gate is a coordinate/state contract: can MuJoCo represent the same
canonical dancer and return the same joint transforms? This package supplies
that probe. It does not supply a physical human model or a dance controller.

The source of anatomy remains `src/kinematics.py::make_dancer`. The probe derives
its MJCF parent/body tree directly from that function. The accepted canonical
source is `data/phrase_step33.json`, bound to its successful inspection report.
No model weights, human recordings, motion capture, or example humanoid assets
are used.

## Install and run

Save `DanceMotion-Step34-MuJoCo.zip` into `~/Downloads/`.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test ! -L tools
mkdir -p tools
mkdir tools/mujoco_step34
python3 -m zipfile -e "$HOME/Downloads/DanceMotion-Step34-MuJoCo.zip" tools/mujoco_step34

bash tools/mujoco_step34/run.sh 2>&1 | tee data/mujoco_step34_setup.log
SH
```

The explicit `mkdir` refuses an existing destination instead of overwriting a
prior package. The setup script refuses an existing environment or output run.
A failure stops the block. Preserve the log, environment, and partial outputs;
do not delete them, loosen tolerances, or rerun earlier Step 33 installers.

This action downloads MuJoCo 3.14.0 and its Python dependencies from public PyPI.
It uses the already installed `uv` and `python3`. The interpreter is not upgraded
or downloaded. Package installation and the uv cache are contained in
`tools/mujoco_step34/`. It uses binary wheels only and refuses a source-build
fallback. PyPI publishes a 3.14.0 CPython 3.14 x86-64 Linux wheel for the user's
reported Python environment; local installation remains the compatibility test.

No sudo, system-package installation, Blender-Python changes, GPU reservation,
model training, rendering, or writes to existing project source are involved.
The package does not use a MuJoCo viewer or OpenGL rendering context. No PyTorch,
JAX, MJX, Warp, Gymnasium, or dm_control layer is required for this gate.

## What the native probe does

1. Checks the five imported project modules against the inspected source hashes.
   Validates source JSON, source digest, complete timestamps, actor coverage, and
   accepted report counts. The report is a provenance receipt; the .blend is not
   reopened or reverified by this program.
2. Generates an MJCF tree with one free root and 31 quaternion ball joints. Names
   and offsets come from the canonical rig. Resolves compiled qpos addresses by
   joint names rather than depending on a guessed flat-array order.
3. Calls `mj_kinematics` on each supplied state. No `mj_step` or `mj_forward` is
   called. The latter would also compute dynamics quantities that this gate does
   not need.
4. Checks all 32 joint positions and orientations against the existing independent
   canonical FK, and returns qpos to canonical state for a round-trip comparison.
5. Evaluates the EXISTING shoe-geometry function using MuJoCo world transforms
   and compares the derived vertices to canonical shoe vertices. This does not
   create shoe collision meshes in MuJoCo.
6. Runs 17 mapping controls (root rotations/inversion, multi-axis joint rotations,
   quaternion sign equivalence, and sparse-state reset), three out-of-order
   source-sample rechecks, and rejects an injected 1 mm native root error.
7. Rechecks input bytes before writing its success report, recording native engine,
   Python and dependency versions, the model XML and adapter digests, counts,
   worst discrepancies, and scope limitations.

For the accepted Step 33 clip, expected coverage is 192 samples / 1,920 person
states / 61,440 joint positions / 61,440 orientations / 330,240 derived shoe
vertices. These are expected counts, not measurements obtained in the assistant
workspace. The same one-person model is reused for each actor state; this is not
simultaneous ten-person dynamics.

Tolerances for double-precision pose mapping are 1e-9 m for positions and derived
vertices and 1e-10 for sign-invariant unit-quaternion component distance. These
are coordinate-consistency tolerances, not physical or visual accuracy claims.
They do not replace or modify the existing Blender 1e-6 m audit.

## Important mass and collision boundary

MuJoCo requires positive inertials for these moving bodies. The pose-only
compiler fixture therefore has explicit dummy inertials: 1 kg and a diagonal
0.01 kg m^2 per joint body. There are no collision geoms or actuators, and gravity
is zero. THESE ARE NOT HUMAN MASS PROPERTIES. The XML filename and its embedded
scope text identify it as a kinematic test model. Do not use it to measure
support forces, balance, dynamic tracking, or plausible dance.

Every child is a ball joint here because the existing canonical representation
permits full parent-relative quaternion rotations. This is not a claim that
human knees, elbows, or every point in the foot have three unrestricted physical
rotational degrees of freedom. A physical body profile needs explicit admissible
joint motion, inertia, contact shapes, material/friction parameters, and controls.

The current ballet slipper deforms across several joint frames. A generic rigid
mesh collider is not automatically the same surface; MuJoCo's standard mesh
collision path uses convex hulls. The contact model must be deliberately chosen
and its differences from the reference slipper measured before using it as
physical contact evidence.

## Success and return evidence

Expected progress:

```text
STEP34_CONTRACT_TESTS
STEP34_CREATE_ISOLATED_ENVIRONMENT
STEP34_INSTALL_MUJOCO
MUJOCO_MODEL_COMPILED
MUJOCO_MAPPING_CONTROLS_PASS
MUJOCO_POSE_CHECK ...
MUJOCO_POSE_BRIDGE_VERIFIED
```

Successful outputs:

```text
data/mujoco_step34/report.json
data/mujoco_step34/pose_model_NOT_PHYSICS.xml
data/mujoco_step34/joint_mapping.json
```

Return the terminal output and `data/mujoco_step34/report.json`. For failure,
return `data/mujoco_step34_setup.log` and `failure.json` if one was produced.
No screenshot is needed: this gate does not open a window. It does not change or
rebuild `scenes/phrase_step33_inspection_fixed.blend`.

## Next physical gates (not implemented by this package)

**Physical model and contact qualification:** one dancer, explicit body inertias
and joint constraints, measured approximation of the articulated foot/shoe
contact surfaces, floor/friction parameters. Test known simple contacts before
attempting full-body balance.

**Dynamics and controller:** gravity/drop/settling checks, then an actuated
standing task and slow reference tracking. In this stage physics evolves qpos
and qvel from forces and controls; repeatedly overwriting positions with the
reference is not physical tracking. Reference and actual motion are separate
quantities, not competing truths. Falls, slips, tracking errors and excessive
actuation remain recorded failures rather than renderer corrections.

**Return to canonical rendering:** record actual simulated state into the same
canonical pose representation consumed by the existing geometry/Blender path.
An engine trajectory adapter must use appropriate simulation-rate timing, not
pretend that the 24 fps recording clock is automatically a valid solver timestep.

Only after those gates should physical clips expand to ten interacting dancers,
contact transitions, turns, jumps, and floorwork. Appearance controls and the
perspective capture exporter remain future scene-generation tasks; training is
still deferred.

## Evidence at delivery

`validation.json` and `pure_tests.log` describe the performed standard-library
checks. No MuJoCo distribution is installed in the assistant runtime, and package
retrieval there was unavailable. Native compilation, pose parity and the injected
native-state test have NOT been executed here. The user's command above is the
native acceptance step. Mocked data is never reported as native MuJoCo evidence.

## Official references consulted

- https://pypi.org/project/mujoco/3.14.0/
- https://mujoco.readthedocs.io/en/3.14.0/XMLreference.html
- https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html
- https://mujoco.readthedocs.io/en/stable/python.html
- https://docs.astral.sh/uv/pip/environments/
- https://docs.astral.sh/uv/reference/cli/
