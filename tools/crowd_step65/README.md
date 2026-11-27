# DanceMotion — Step 65: ten dancers, five camera streams

Step 64 is closed: the returned three-person measurements passed review and you accepted the clearer surface-point interpretation with “looks consistent now.” Step 65 advances the accepted crowd roadmap with **25 new native images** of the existing ten-person scene.

## What this experiment does

| Item | Declared workload |
|---|---|
| Recorded world | Existing `data/physics_step52_ten.json` and its accepted `.blend` |
| Dancers | Ten persistent IDs, using two already accepted recorded performances |
| Source samples | Frames **701, 725, 749, 773, 797** |
| Original time | Approximately **7.00, 7.24, 7.48, 7.72, 7.96 seconds**; exact source timestamps are retained |
| Fixed cameras | Existing `room_NE`, `room_NW`, `room_SW`, `room_SE`: **20 RGB images** |
| Moving camera | Existing Step 60 path and optics for `camera_occlusion_001`: **5 RGB images** |
| Complete joint targets | 320 per timestamp; **1,600 timestamped 3D targets** |
| Per-view joint projections and first-surface queries | **8,000** each |
| Persistent material points | **4,140**, including all ten dancers |
| Per-view material-point queries | **103,500** |
| Native mesh snapshots | **5** |

These are five ordered samples spanning 0.96 seconds. They are not labelled as a continuous video or a 25 fps capture. The output preserves the original floating-point timestamps rather than replacing them with rounded display times.

The crowd uses the already accepted Step 52 ten-person arrangement: two rows at Y = −1.2 and +1.2 m, with columns X = 0, −2, +2, −4, +4 m in the existing ID order. Step 64's specially placed third actor remains part of that earlier attribution fixture. Step 65 explicitly returns to the accepted ten-person source; it does not silently treat the special three-person arrangement as its prefix.

## Install and run

Save `DanceMotion-Step65-Ten-Dancer-Temporal-Cameras.zip` in `~/Downloads`, then run the ZIP directly:

```bash
python3 -B "$HOME/Downloads/DanceMotion-Step65-Ten-Dancer-Temporal-Cameras.zip" \
  --project /home/dflanag3/Projects/DanceMotion
```

The ZIP verifies its complete file inventory and hashes, installs its exact bytes into the new `tools/crowd_step65` directory, and enters the project runner. An identical existing installation can be reused; a changed or partial installation is preserved and refused. Experiment outputs are still create-only. The ZIP does not resume or overwrite an earlier capture attempt.

The installed entry point is `python3 -B tools/crowd_step65/run.py --project .` from the project directory. Both invocations reach the same runner.

Use the same Python environment and Blender **5.0.1** that completed Step 64. The runner uses the installed implementations and adds no dependencies. It needs the existing `scenes/physics_step52_ten_inspection.blend`; the old native receipt pins its exact hash. No new recording import or animation bake is requested.

The runner verifies its package, accepted inputs, native file, source provenance and full-source geometry before creating experiment outputs. It then:

1. Captures and separately verifies the twenty fixed-camera images using `tools/capture_step40/capture.py` and its existing verifier.
2. Binds the moving-camera request to those actual fixed annotations, then captures and verifies its five images through the same renderer. The accepted camera API requires this baseline; each new RGB image is rendered once.
3. Reopens the unchanged original native scene, copies its evaluated geometry at the five times, and measures all five calibrated views with the existing Step 54/59 geometry and ray code.
4. Recomputes every material and joint query in the separate ordinary-Python process. It also checks the actual mesh/frustum results using the existing Step 62 domain code.
5. Builds references to the original capture files for the existing Catalog, Store, Supervisor and TemporalReader. It checks camera selections and temporal delivery, writes an offline review, and creates the return ZIP.

The source `.blend` is checked before and after the run. Capture and measurement do not save it, rebuild its animation, step a simulation, or change the accepted project sources.

## Moving-camera framing is an explicit domain choice

The exact accepted Step 60 trajectory moves from X = −0.4 to +0.4 m at Y = −4.5 m and Z = 1 m, looking at the fixed world point `[0, 0, 1]`, with its original holds and quintic interpolation. It does not follow an actor using simulator pose feedback.

That path fully framing the original two people does not imply that it frames ten. The existing full-body v1 constraint correctly rejects the larger arrangement. Step 65 uses the already supported **v2 request with explicit partial-view semantics**. The four fixed cameras retain the stronger existing full-source 5% framing gate. The moving camera retains pose, optics, source-time, clipping, material, scene-invariance and clearance checks, while actual actor framing is measured separately.

Source-level bounds predict partial or outside views for some outer dancers. Actual `full`, `partial`, `outside`, or `boundary_only` relations are produced from the evaluated native triangles. An actor can intersect the camera frustum yet be obstructed by another surface. Frustum intersection, material-point exposure and image-based detectability are separate quantities.

## What the catalog and temporal checks prove

The catalog audit checks **all 32 camera subsets at each of the five times**, including the empty selection. Every exposed point retains the identities of the actual contributing observations. The complete ten-person, 32-joint targets remain unchanged under camera selection.

The unchanged temporal reader runs a fixed single-camera sequence, the four fixed cameras, all five cameras, and a declared **5 → 4 → 1 → 0 → 5** delivery sequence. The one-view event uses the moving camera. At the zero-view event, history may remain available with its correct age, but current exposure support is empty. Restoration delivers only the new images; it does not backfill withheld samples. History is bounded to three received samples per stream.

Ordinary sensor packets carry image bytes, opaque routing tokens, timestamps and image dimensions. Simulator person IDs, world grouping, camera calibration, hidden poses, frustum classifications and obstruction labels stay in supervisor references. These are delivery and evidence-accounting checks, not learned tracking, identity association or fusion.

## Review and return

Expected completion:

```text
TEN_DANCER_TEMPORAL_CAMERA_SMOKE_VERIFIED
STEP65_RETURN_PACKAGE_CREATED .../data/crowd_step65_return.zip
STEP65_REVIEW .../renders/crowd_step65/index.html
```

Open:

```bash
xdg-open /home/dflanag3/Projects/DanceMotion/renders/crowd_step65/index.html
```

Check the ten-person fixed views first, then the moving camera across the five samples. Outer actors may cross the moving view's edges. The review identifies actual geometric domains, per-camera point measurements, selected-camera support and delivery/history age. Its supervisor labels do not become recording inputs.

Return **`/home/dflanag3/Projects/DanceMotion/data/crowd_step65_return.zip`**, the terminal ending, and any visual observations. No new camera purchase or training run is part of this step.

If preflight fails, no experiment output directory is created; paste the reported error. A failure after output creation preserves its partial files and attempts to create `data/crowd_step65_failure_return.zip`. Preserve those files and return the failure ZIP. Existing output is deliberately refused, so rerunning after a failure requires diagnosis rather than deleting the evidence.

## Measurement meaning and limits

Surface measurements retain the accepted **primitive material-point exposure** contract. A point on the far side of a visibly present torso can be hidden, and component meshes can overlap. The 4,140 samples are not restricted to the external skin of a unified body, are not uniformly sampled surface area, and do not establish a visible-body percentage. Unresolved boundary records remain unresolved.

The ten optical instances reuse two recorded performances from one parent experiment. This tests scene complexity, identity bookkeeping, camera domains and evidence delivery. It does not add ten independent performances, establish physical interaction between dancers, or supply independent train/test episodes. Split assignment remains unassigned.

New physically qualified motion episodes, grouped dataset splits and learned perception are later gates. This package makes no learned-model accuracy claim. Its native render, mesh and visual acceptance steps remain pending until run on your machine.

## Evidence supplied with the package

`evidence/preplan/` contains the accepted-source feasibility analysis and hash bindings. `validation/` records the actual source-plan check, automated tests and independent code review. These distinguish real returned evidence, constructed tests and unexecuted native work. `SHA256SUMS.json` covers every package file except itself.

The archived planning and independent validation scripts preserve their original analysis-workspace path assumptions and may require those input archives to be staged before repetition. The executable ZIP command above is the supported project workflow.
