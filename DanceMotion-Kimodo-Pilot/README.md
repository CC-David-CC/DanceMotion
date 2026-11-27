# DanceMotion: small Kimodo pilot with 1, 3 and 10 dancers

This package generates a small motion-reference and multicamera dataset using
**Kimodo-SOMA-RP-v1.2**, then exports matching Blender annotations and native
MuJoCo kinematic references.

**Delivery status:** the generation package has been implemented and its
scene/export/render path has been checked with explicitly constructed validation
motions. Genuine Kimodo inference has **not** run in the preparation workspace:
it has no CUDA GPU or installed PyTorch. This archive contains the launcher,
configuration, source code, and validation summary; it does not contain the
20 generated performances or the intended 240-image dataset.

## The batch

| Item | Planned output |
| --- | --- |
| Model | Kimodo-SOMA-RP-v1.2 |
| Source performances | 20 separately seeded clips, ten per motion group |
| Motion groups | Arm sweeps with torso sway; small steps with weight shifts |
| Native clock | 30 Hz, 120 samples per four-second clip |
| Dancer counts | 1, 3 and 10 for each group: six scene sequences |
| Views | Four fixed cameras and one moving camera |
| Capture times | 0, 0.5, 1, 1.5, 2, 2.5, 3 and 3.5 seconds |
| Images | 40 per scene, 240 total, at 640 × 480 |
| Person-image observations | 1,120 |
| Joint projections | 86,240 across all 77 SOMA joints |
| MuJoCo output | Six MJCF models and full-rate qpos/qvel reference sequences |

The two prompts and all seeds are in `config.json`. Ten people in a scene use
ten separately sampled source performances. This is composition of independent
single-person generations; it does not claim learned interaction, coordinated
choreography, or ten-person generation in one model call.

The count conditions are nested. `dancer_001` has exactly the same source,
time, placement and color in its one-, three- and ten-person scenes. Dancers
002 and 003 are likewise shared between the three- and ten-person scenes.
One master layout and camera definition are shared across the entire batch.
The full group determines framing, so the one-person view deliberately retains
the same image scale and surrounding space.

## Run on the NVIDIA GPU computer

Use a Linux environment with the NVIDIA driver working, Python 3.10–3.12,
Python development headers, Python venv support, Git, a C++ compiler, and Blender
on `PATH`. Blender **4.3.2** was used for preparation checks. The installer creates
an isolated `.venv` in this folder; it does not install OS packages or change
other projects.

After extracting the ZIP:

```bash
cd DanceMotion-Kimodo-Pilot
bash setup.sh
```

The supplied installer selects PyTorch 2.9.1 with CUDA 12.8 wheels and MuJoCo
4.0.1. It verifies that PyTorch can see the GPU. The CUDA wheel/driver combination
and the complete Kimodo installation still need to be exercised on your GPU
machine. Installation and first generation need internet access for code,
dependencies and model weights. Kimodo's compiled cleanup dependency may fetch
Eigen while building.

Kimodo's text encoder requires access to the gated
[`meta-llama/Meta-Llama-3-8B-Instruct`](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
repository. If this machine is not already authorized, obtain access on Hugging
Face and sign in locally:

```bash
.venv/bin/hf auth login
```

Then run:

```bash
bash run.sh
```

The default output is a new timestamped directory under `runs/`. To select a
destination explicitly:

```bash
bash run.sh /absolute/path/to/dancemotion-kimodo-pilot
```

If Blender is elsewhere, set its executable before running:

```bash
export BLENDER_BIN=/absolute/path/to/blender
bash run.sh /absolute/path/to/dancemotion-kimodo-pilot
```

The source model loads once, generates the twenty clips sequentially, then the
pipeline assembles, checks and renders all six scenes. The text encoder is
explicitly set to local mode. Rendering uses Cycles on CPU with 64 samples,
so Blender GPU setup is not an additional requirement. Source generation uses
the CUDA device.

Preview the planned counts without downloading weights:

```bash
.venv/bin/python run.py --plan
```

## Outputs and completion

Open the output directory's `index.html` after the terminal prints
`DATASET_COMPLETE`. Completion requires a final `report.json` with
`"status": "complete"`, 240 decoded images and 86,240 projection records.
An expected-count file alone is not evidence that generation or capture ran.

The principal files are:

| Location within the output directory | Contents |
| --- | --- |
| `sources/skeleton.json` | The skeleton read from the actual loaded model |
| `sources/ensemble_a/` and `sources/ensemble_b/` | Native source NPZ files and individual provenance JSON records |
| `sources_index.json` | Source IDs, hashes, native clocks and contact-channel names |
| `scene_index.json` | Master placement, cameras, source consistency checks and scene input hashes |
| `scenes/<scene_id>/scene.json` | People, source assignments, capture times, placement and cameras |
| `scenes/<scene_id>/skeleton.json` | Derived world-coordinate skeleton and shared proxy geometry |
| `scenes/<scene_id>/motion.npz` | Full-rate scene motion arrays |
| `scenes/<scene_id>/mujoco/` | `model.xml` and `reference.npz` |
| `scenes/<scene_id>/renders/` | PNG images, per-view NPZ annotations, calibration and render report |
| `scenes/<scene_id>/completion.json` | Per-scene output inventory and hashes |
| `report.json` and `index.html` | Final verification result and offline image gallery |

The source NPZ retains Kimodo's native arrays. Scene motion arrays use
`[time, person, joint, ...]` ordering, with `timestamps_s` defining sample times.
The four-second clips have samples from 0 through 119/30 seconds; there is no
extra duplicated endpoint frame at 4 seconds.

Annotations include projected image coordinates, camera depth, in-frame and
clip-range masks, and the owner/class of the first surface intersected by a
camera-to-joint ray. Camera intrinsics and transforms are saved for every
capture, including every moving-camera position. Consult the generated
`annotation_schema.json` for field values and missing-distance semantics.

## Use the references in MuJoCo

Check a completed scene without opening a viewer:

```bash
.venv/bin/python export_mujoco.py \
  --scene /absolute/path/to/dancemotion-kimodo-pilot/scenes/ensemble_a_n10/mujoco
```

Replay it in the native viewer:

```bash
.venv/bin/python export_mujoco.py \
  --scene /absolute/path/to/dancemotion-kimodo-pilot/scenes/ensemble_a_n10/mujoco \
  --gui --loop
```

These references provide target trajectories for subsequent tracking work.
They are **kinematic references**: playback sets joint coordinates and calls
`mj_forward`. No actuator policy, physical tracking, collision response, balance
or contact-force result is established by this batch. qvel is calculated with
MuJoCo's position-difference operation; its last sample repeats the final interval
estimate. Inertias are explicitly marked as illustrative placeholders.

## One consistent motion representation

The recovered earlier DanceMotion mannequin has a different joint structure
from native SOMA77. This pilot uses SOMA77 directly and shared capsule/sphere
geometry for Blender and MuJoCo. It does not retarget into the earlier mechanical
rig or provide a fitted SOMA body mesh.

Native Kimodo data are retained in their original frame. Derived scene data are
right-handed, metres, Z-up and +X-forward. The conversion is
`(x_world, y_world, z_world) = (z_native, x_native, y_native)`, followed by each
person's fixed placement. It is a proper rotation, not a reflection.

At that boundary, validated local rotation matrices are projected to their
nearest proper rotations to remove floating-point roundoff. Root translations
and those rotations define one forward-kinematic scene state. Positions,
global rotations, bounds and cameras all derive from it. Correction magnitudes
and differences from native output are recorded; deviations above the existing
0.2 mm / 0.0002 rotation-element consistency limits stop the run.

MuJoCo checks all saved frames against that same scene state with a 0.01 mm
position tolerance. Blender checks native joint placement and independently
cross-checks projection using its own camera API. First-surface labels refer to
the rendered proxy mesh; a ray hitting the same person's body is not a claim
that an internal joint is anatomically visible.

Contact labels remain generator predictions. Their actual four- or six-channel
layout is saved explicitly and kept separate from the skeleton's foot-joint
list. They are not treated as measured forces.

## Restart and provenance

Resume the same output directory using unchanged code and configuration:

```bash
bash run.sh /absolute/path/to/dancemotion-kimodo-pilot --resume
```

Sources are reused only after their metadata, checksums and native kinematics
pass. Scene inputs and completed scene outputs are checked against their saved
hashes. Incomplete render/export attempts are preserved under distinct names
before retrying. A source missing either its NPZ or provenance partner is
reported as incomplete and is not silently regenerated or overwritten. If a
run stops there, preserve that failed run and start a new output directory.

Kimodo code is pinned to commit
`e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954`. The public model loader does not accept
a Hugging Face snapshot argument, so the pipeline records the selected cached
snapshot and checkpoint hashes when available; it does not claim an independently
pinned weight revision. Prompts, effective sanitized prompts, seeds, runtime
versions, cleanup settings and native array shapes are recorded per source.
Bitwise equivalence across different GPU/runtime combinations is not promised.

All nested scenes share source performances. Keep source groups together in any
later train/evaluation split to avoid leakage. This pilot does not designate a
training split or report a learned-model improvement.

## Preparation evidence and sources

`VALIDATION.json` separates the checks actually completed during preparation
from the model generation and full capture that remain pending. Constructed
test motions are not included in this archive and must not be counted as
Kimodo outputs.

Primary implementation references:

- [Official Kimodo installation and Hugging Face access instructions](https://research.nvidia.com/labs/sil/projects/kimodo/docs/getting_started/installation.html)
- [Reviewed Kimodo source revision](https://github.com/nv-tlabs/kimodo/tree/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954)
- [Kimodo model implementation at that revision](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/kimodo/model/kimodo_model.py)
- [Native skeleton definitions at that revision](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/kimodo/skeleton/definitions.py)
