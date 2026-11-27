# DanceMotion — Human-Operated Build Handoff

**Resume point: Step 26 complete. Next milestone: a surface-consistent synthetic motion sequence.**

**Project:** `/home/dflanag3/Projects/DanceMotion` on `codiserver`.

**Operating mode:** An assistant designs and directs the implementation; David executes commands, inspects the local application, and returns evidence. Continue that collaboration. Do not silently replace it with an autonomous Codex assignment or a new project ZIP.

**Evidence boundary:** This handoff describes the code developed in the conversation, the Step 26 updater, and David’s returned terminal log and images. It is not a fresh remote inspection or a complete repository snapshot. The latest run is from the evening of October 29, 2026, Eastern time; its UTC backup timestamp begins October 30.

## 1. The goal

Build a fully digital experiment that generates articulated dancers, renders camera streams, trains an observer from those images, and evaluates its reconstruction against hidden simulator truth. Eventually, the observer should watch one person or several people across one or more camera streams and recover a temporally coherent scene with identities, anatomy, movement, contact estimates, and uncertainty.

The system must address the original seven requirements: pelvis motion; the entire articulated spine; collective foot/toe articulation and the distinctions among pointed, demi-pointe, and en pointe configurations; internal/external limb rotation; floorwork with changing body support regions; inversion; and internal/external joint points, currently interpreted as medial/lateral anatomical landmarks rather than rotation angles.

**This is not primarily a shoe-modeling project.** The shoes are the current test case for keeping anatomy, rendered surfaces, and ground-truth measurements consistent. The destination is an end-to-end synthetic perception-and-motion system.

The foot is shoe-covered. Use collective toe-group/MTP articulation inside a continuous shoe surface; do not introduce five individually tracked toes without a new requirement. A soft ballet slipper and a load-bearing pointe shoe are different proposed models. The current slipper does not implement en pointe.

Initial development is synthetic-first: no recorded human movement, motion-capture trajectories, human tracking labels, or human-trained pose weights in this baseline. Reuse software, algorithms, architectures, and suitable procedural assets, but audit provenance. A synthetic render driven by captured human motion does not satisfy this strict baseline. Introduce human data or pretrained human-pose weights only in a later, explicitly authorized transfer phase.

Representation lifting and lowering are part of the eventual goal. One canonical body state should support skeletons, meshes, anatomical measurements, 2D projections, and movement semantics. Forward derivation can be deterministic; inverse fitting or learned lifting is generally ambiguous. Do not claim that a sparse skeleton uniquely recovers hidden spinal, axial-rotation, or shoe detail. Preserve evidence, uncertainty, and the distinction between measured and inferred quantities.

## 2. How the assistant uses the human as a tool

David is the **authorized local execution and observation interface**. The assistant does not have an established shell connection to his workstation. Commands written in chat do not execute there until David runs them. Reading an uploaded file is not inspecting the live repository.

The assistant supplies the engineering work: interpret the objective, inspect available source and evidence, choose the next bounded change, write the implementation and tests, state what will change, and diagnose the returned result. David supplies local action and sensory feedback: paste commands, run scripts, open Blender or images, describe playback, and return terminal output or screenshots. David retains permission authority and can interrupt or redirect the work.

The working loop is:

1. **Choose a bounded result.** Explain the next observable capability and its acceptance condition, not another broad project plan.
2. **Provide an executable step.** Give exact commands or an inspectable update script, its working directory, affected files, dependencies, and overwrite behavior.
3. **Receive evidence.** David runs the step and returns output and, when useful, images or video. Treat both success messages and failures as observations to evaluate.
4. **Decide from that evidence.** State what passed, what remains unproven, and the next action. A generated command is not a completed change.

The human should not have to invent missing implementation details. Conversely, do not treat him as a blind copy-and-paste mechanism: explain meaningful architectural changes and respect his judgment about the result.

Ask for targeted source snippets or files when the current implementation is unknown. Do not fabricate successful local tests, infer unseen files from old filenames, or repeat the initial hardware survey unnecessarily. If something fails, return a diagnosis and a corrected bounded step rather than asking David to solve the design himself.

Sudo is available locally, not blanket authorization. Never request the password. Explain and obtain approval for privileged changes, installations, credential use, destructive actions, or writes outside the project. The current build needs none of these. Keep routine changes within the project and preserve recoverability.

The next assistant should continue in this mode until David explicitly changes it. A later Codex agent can inherit the tested project, but this document is not permission to bypass the present collaboration.

## 3. Design rules

**Fix the model rather than hiding its contradictions.** Preserve the objective and explicit constraints, not an earlier implementation merely because it exists. When changing an abstraction, identify the failed invariant and the consequences of the new design.

**One body, many poses.** Standing, floorwork, inversion, and shoe articulation use the same rig. Do not create separate skeletons for each pose or separate single-person and multi-person systems.

**Derived data is not competing authority.** Joint positions, surface vertices, annotations, and images derive from articulated state. Exporting them is appropriate at a boundary; independently editing them to force agreement is not.

**Rendering must not secretly repair motion.** No lowering only the shoe mesh, hiding neighboring dancers to manufacture good diagnostics, or altering labels to match an incorrect image.

**Tests should enforce the intended domain.** An explicit rig or schema change can require a corresponding contract-test change. Do not loosen tolerances or delete assertions merely to obtain PASS output.

**Kinematics, contact geometry, and dynamics are distinct.** Geometric floor contact does not establish force-bearing support, balance, non-slip motion, or a physically realizable dance transition.

## 4. Verified checkpoint

Step 26 was installed successfully, the scene manifest was regenerated, Blender rendered the updated scene, and both scene-validation scripts passed. This is now operator-executed evidence, not merely a prior assistant prediction. [E1: lines 244–311]

| Property | Latest evidence |
|---|---|
| Canonical rig | 32 joints |
| Current rendered scene | Three people, one frame |
| Cameras | Six: front, diagonal, feet, and three person-centered shoe inspection views |
| Active surfaces per person | 25 non-foot capsules plus two shoe meshes |
| Shoe mesh per foot | 86 vertices, 168 triangles |
| Independent projection checks | 576 projections; maximum error 0.0007279042479641513 pixels |
| Blender shoe-mesh/label floor-clearance agreement | Maximum discrepancy 5.960464649623631e-09 meters |
| Shoe framing | Both target shoes fit; neighboring actors lie outside the diagnostic views |

The topology and deformation figures come from the updated shoe tests; the render and camera results come from the latest local run. [E1: lines 213–225, 283–311]

Latest surface measurements:

| Configuration | Root Z | Heel clearance | Forefoot clearance | Minimum shoe clearance |
|---|---:|---:|---:|---:|
| Flat | 0.970 m | 0.0000 m | 0.0000 m | 0.0000 m |
| Demi-pointe | 1.048 m | 0.1219 m | 0.0000 m | 0.0000 m |
| Pointed, airborne | 1.264 m | 0.3833 m | 0.2165 m | 0.1500 m |

These are measurements of the simplified simulated surfaces, not human anatomical measurements or universal ballet definitions. [E1: lines 227–235, 302–305]

The updater’s staged preflight ran 11 mathematical test scripts. The active surface tests included a 122-configuration bounded foot sweep, translation invariance, rejection of obsolete foot capsules, and preservation of palm-contact inversion. Two additional scene scripts passed after local regeneration. Do not turn these script counts into a claimed count of independent unit cases. [E1: lines 128–242, 299–311; E2: MATH_TESTS]

The small numerical discrepancies above measure agreement between implementations using the same synthetic state. They are not tracking accuracy, real-world measurement precision, or evidence of a trained observer.

## 5. Current architecture and authoritative surfaces

The current active path is:

```text
Articulated scene states: people, root positions, local joint rotations
    -> canonical forward kinematics
    -> world joint positions and orientations
    -> non-foot capsules + deforming shoe meshes
    -> surface clearances and region samples
    -> Blender images + projected landmarks + exported ground truth
```

The future observer will consume only its declared sensor inputs, initially rendered RGB and any explicitly permitted calibration. Ground truth remains on the supervisor/evaluator side. Current simulator IDs, pose labels, joint coordinates, and contact answers must not leak into observer inputs.

Step 26 corrected two discrepancies: the shoes initially floated above capsule-defined contacts, and the neutral shoe’s sole did not provide level heel and forefoot regions. The corrected shoe uses fixed rest-shape dimensions, including separate upper/lower section depths, and a raised arch. It does not reshape itself according to floor height.

The active surface model now removes the ten obsolete foot capsules and substitutes two deformed shoe meshes. `evaluate_surface` rejects callers that try to combine those old foot capsules with the active shoes. Rendering receives the same shoe vertices used for floor measurements. [E2: surface_geometry.py and render_scene.py payloads]

For the current triangulated shoe mesh and horizontal plane, the lowest triangle height occurs at a vertex, so the vertex minimum gives its floor clearance. This is exact for that piecewise-linear mesh—not for a hypothetical smooth or subdivided shoe. The body capsules remain analytic geometric approximations; the reported Blender equality audit specifically concerns shoe minimum height.

`shoe_region_samples` identify currently lowest vertices in named shoe regions. A minimum vertex can change as the shoe rotates. These samples are not persistent material contacts, contact forces, or proof that a region supports the body.

The retained `contact.py` and capsule-only tests are historical diagnostics. Their four heel/forefoot markers and 35-volume model are not the contact authority for the active shoe-equipped scene. Their presence does not justify a parallel production contact pathway.

## 6. Contracts and conventions

Distances are meters. World Z is upward and the current floor is Z = 0. In the neutral anatomical basis, +X is right and +Y is forward; the world axes do not rotate with the dancer. Quaternions use `(w, x, y, z)`, active parent-relative rotations, and fixed parent-frame joint offsets. Global orientation is currently represented by the root/pelvis quaternion; global translation is `root_position`.

The current manifest schema is `dancemotion.scene.v1`. It contains `fps`, frame numbers, and people with IDs, root positions, local rotations, and optional intent labels. Camera configuration currently lives in `render_scene.py`, not in an already completed external camera-specification system.

Current observations use `dancemotion.observation.v2`, with surface model `capsules_and_ballet_slipper_mesh.v1`. The top-level surface specification records floor height, units, active capsules, shoe stations, and radial sampling. Per-person active measurements are `surface_floor_clearances` and `shoe_region_samples`; the old capsule-only/contact-point fields are not the current interface. [E2: observation-schema and renderer migrations]

Relevant current interfaces are:

```python
make_dancer()
rig.forward(rotations=None, root_position=(0, 0, 0))
shoe_mesh(positions, orientations, side, radial=12)
body_capsules(rig)
evaluate_surface(positions, orientations, capsules, floor_z=0.0)
generate_foot_state(rig, ankle_degrees, mtp_degrees, ground_gap=0.0)
```

Do not reuse the pre-Step-26 `generate_foot_state` signature that accepted geometry and contacts. Its return includes `root_position`, `local_rotations`, `positions`, `orientations`, and `surface`.

Current cameras are orthographic and the verified configurations are landscape, square-pixel, zero-shift fixtures. Projection uses top-left image coordinates: U right, V down. Do not promote the current helper into a general camera implementation without tests for the added conventions, intrinsics, pixel aspect, shifts, and perspective behavior.

Projected landmarks are not visibility labels. Internal joint centers may be occluded or enclosed by a shoe even when their projections are well-defined. Define visibility and landmark semantics before using these labels as a detection benchmark.

## 7. Repository map

```text
src/
  kinematics.py          Canonical rig and forward kinematics
  body_geometry.py       Capsule definitions; historical full-body capsule factory
  shoe_geometry.py       Continuous shoe surface and region indices
  surface_geometry.py    Active non-foot capsules + shoe evaluation
  foot_states.py         Surface-aligned procedural foot states
  make_pose_scene.py     Current three-person static scene generator
  render_scene.py        Generic scene renderer and observation exporter
  camera_geometry.py     Independent orthographic projection helper
  contact.py             Historical fixed-point contact diagnostics

tests/
  test_kinematics.py, test_contact.py, test_inversion.py
  test_body_geometry.py, test_handstand.py, test_anatomical_axes.py
  test_feet.py, test_shoe_geometry.py, test_shoe_surface.py
  test_foot_states.py, test_surface_geometry.py
  test_scene_projection.py, test_shoe_views.py

data/pose_scene.json
data/pose_scene_observations.json
renders/pose_scene/*.png
scenes/pose_scene.blend
```

Earlier `first_dancer`, `animate_dancer`, `visualize_collision`, and `render_handstand` scripts/scenes are development fixtures, not automatically current end-to-end entry points. In particular, old scenes may contain 20- or 24-joint geometry. Do not regenerate them indiscriminately with the 32-joint rig and assume compatibility.

The installed updater was `~/Downloads/dancemotion_step26.py`. Its recorded backup is:

```text
data/source_backups/step26-20261030T013801589013Z
```

It updated eight source/test files. It is an expected-old-state migration, not an idempotent project command: do not rerun `--apply` as the way to resume. Backups and their manifest support recovery, but are not a complete repository snapshot. [E1: lines 244–255; E2: build_plan/apply]

## 8. Local machine and dependencies

David reported Ubuntu 26.04 LTS on `codiserver`, an Intel i7-8650U with eight logical CPUs, about 7.7 GiB RAM, and a GTX 1050 Mobile with 2 GiB VRAM. Blender is 5.0.1; system and Blender Python reported 3.14.4; `uv`/`uvx` are 0.13.1. Git and FFmpeg are installed. The reported NVIDIA driver is 580.178.04. About 66 GB was free at the initial survey; that storage figure is not a current guarantee.

The implemented mathematics use the Python standard library; Blender supplies `bpy` and its own math utilities. No pip installation, environment replacement, GPU-training stack, or driver change is needed to continue the present work. `uv` is available for a future isolated dependency environment; do not assume one has already been created.

David has larger GPU machines for later work, but no remote execution or transfer to those machines has been established for this session. Keep early clips small and measure actual resource use before expanding them.

## 9. What is not established

There is no locally verified trained observer in this build. No detector, learned identity tracker, multi-view person association, learned 3D reconstruction, or sim-to-real result has been demonstrated here. Earlier ZIP experiments and their metrics are separate artifacts; do not import their status into this workspace.

There is no dynamics engine, force calculation, balance solver, validated anatomical range model, or non-slip controller. Vertical root placement makes the lowest active surface meet a plane; it does not make a motion physically achievable. The current spine is a short prototype chain, not validated full-spine tracking. Limb axes and medial/lateral landmarks need substantially more work.

No shoe self-intersection certification, body self-collision, person-person collision, arbitrary environment collision, or load-bearing pointe platform exists. Closed topology and positive signed volume alone do not prove a deformed mesh is free of self-intersections.

Three static people are verified. General entry/exit, identity crossings, occlusion, moving cameras, live ingestion, time synchronization, and sustained streaming remain unverified. Current IDs are simulator metadata, not tracking predictions.

The generic renderer updates shoes during frame rendering. Animated shoe playback in a saved `.blend` has not been implemented; earlier code deliberately avoided claiming a saved animated scene for such sequences. Rendered frames/video and interactive Blender playback are separate acceptance targets.

The original seven capabilities are the destination, not a checklist already completed by these numerical tests.

## 10. Next milestone: Step 27

**Generate and inspect a short, reproducible, three-person flat → demi-pointe → flat sequence using the existing active surfaces and renderer.** Do not add another skeleton, shoe representation, camera workaround, or physics engine merely to reach this first temporal checkpoint.

Use the current one-scene/many-people structure. Give people persistent nonsemantic IDs such as `dancer_001`, and vary their motion phase so synchronized camera streams contain distinct temporal states. Keep intent labels separate from sensor inputs. Express motion through local joint rotations and root placement, not independently animated world-space landmarks.

A proposed working target is 96 frames at 24 fps; first render a smaller smoke sample through the same path. This is a proposed next task, not existing output. Derive timestamps unambiguously from the sample index and fps. Cameras must observe the same state at each timestamp.

Do not impose the static fixture’s acceptance conditions on a general sequence. `test_scene_projection.py` currently includes pose-specific IDs/clearance expectations, and `test_shoe_views.py` explicitly expects one frame and the three static IDs. Preserve those regressions and add sequence-appropriate checks that exercise shared code; do not weaken the static tests to fit new output.

Acceptance requires consistent identities and complete frame/view coverage; matching FK states, rendered geometry, and labels at every rendered frame; nonnegative active-surface clearance; toe/forefoot grounding and heel elevation at the intended phases; and independent reprojection checks for all emitted annotations. Examine projected bounds, not only projection error, so off-screen joints are not mistaken for useful image coverage.

Inspect temporal derivatives, floor sliding, and changes in the lowest contact vertex. Smooth input angles alone do not prove smooth support transitions. If non-slip support is required, define and constrain a persistent material contact rather than pretending a changing minimum vertex is a planted foot. Do not conceal discontinuities by smoothing the rendered mesh independently of the state.

The result should be a short video plus frame-aligned truth and a measured report. Label it prescribed kinematics, not a physically validated relevé. Actual local playback is part of this step.

## 11. Subsequent milestones

After temporal rendering is verified, add narrowly scoped general scene tests: actors entering and leaving, overlap and occlusion, varied shapes/appearances, and explicit sensor metadata. Diagnostic cameras may be positioned using simulator truth; an observer cannot receive oracle-selected crops or IDs unless that is declared as privileged assistance.

Next, add physically meaningful support, anatomy, and dynamics where required, using the canonical state and explicit engine adapters. Articulated collision/deformation approximations must be documented and tested against the reference surfaces. A force solver must not silently replace the existing reference geometry with an incompatible representation.

Then establish the first learned RGB observer trained from scratch on synthetic inputs. Separate rendering/label generation, learning inputs, and evaluation. Compare an oracle geometry baseline with the learned result rather than presenting oracle triangulation as perception. Split held-out motion parameters, actors, appearances, cameras, and sequences; avoid near-identical adjacent-frame leakage and diagnostic-color shortcuts.

Finally, expand temporal multi-person reconstruction, representation fitting and uncertainty, and only then an explicitly authorized human-data transfer study. Recheck dependency and dataset provenance when that phase begins; earlier model recommendations are not a verified dependency inventory for this build.

## 12. Resume procedure

Begin by acknowledging that Step 26 is locally verified. Do not tell David to reinstall it or re-prove the old 5 mm discrepancy. State that the next target is the short motion sequence. Request only current source needed to make the next edit safely—particularly `render_scene.py`, `make_pose_scene.py`, and the active surface interfaces when not already available.

Before modifying files, inspect the working tree state and make a recoverable checkpoint. Git is installed, but repository initialization or a clean tree has not been confirmed. Do not assume either. Preserve user edits; regenerate outputs only when their scope and overwrite behavior are stated.

A read-only-to-source mathematical recheck, when needed, can use:

```bash
cd ~/Projects/DanceMotion || exit 1
for test in \
  test_kinematics.py test_contact.py test_inversion.py \
  test_body_geometry.py test_handstand.py test_anatomical_axes.py \
  test_feet.py test_shoe_geometry.py test_shoe_surface.py \
  test_foot_states.py test_surface_geometry.py
do
  python3 "tests/$test" || exit 1
done
python3 tests/test_scene_projection.py &&
python3 tests/test_shoe_views.py
```

The last two tests require the already generated Step 26 fixture. Do not regenerate it just to hide a mismatch; investigate which source or output changed. Do not run Python with optimization that disables these assertion-based tests.

When source changes intentionally require regeneration, the established current entry points are `python3 src/make_pose_scene.py` and `blender -b -t 2 --python-exit-code 1 --python src/render_scene.py`. The `--python-exit-code 1` argument matters: a failing Blender Python script must not be treated as successful merely because Blender exited. Keep useful logs and show the error path rather than only truncating to a success-looking footer.

For every checkpoint, record what changed, what was actually executed, the measured result, generated artifacts, remaining limitations, and the next bounded objective. If a check fails, stop the dependent step and inspect the cause. Avoid accumulating fragile text-replacement patches after the architecture changes; use inspected source and deliberate migrations or complete small-module replacements.

**Continuation instruction:** Continue building DanceMotion with David at the Ubuntu terminal. The assistant is responsible for the next implementation and its tests; David performs local execution and returns evidence. Preserve the verified Step 26 active-surface model, and make the next earned result a temporal synthetic sequence—not another unsupported claim of completed tracking.

---

### Portable evidence references

**E1:** User-provided terminal log, `Pasted text(20261030-013845).txt`. Line references use the original supplied log. It records Step 26 staged tests, installation, regenerated rendering, surface measurements, 576 projection checks, and framing checks. A verbatim copy accompanies this guide in `evidence/step26-operator-log.txt` when those files are saved together.

**E2:** Uploaded `dancemotion_step26.py`. Its source was inspected for payloads, active interfaces, schema changes, preflight behavior, and backup/install behavior. This guide does not substitute for inspecting the user’s current working files before editing them.

Environment, original goals, coordinate conventions, earlier implementation history, and the human-operated workflow are recorded in the preceding conversation. The roadmap is proposed continuation, explicitly not evidence of completed functionality.
