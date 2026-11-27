# Step 30 — an inspection camera and sampled native playback

## Scope change

Training and learned-observer evaluation are deferred. The immediate direction
is a configurable synthetic dance stage: a box room, one through ten dancers,
shared or varied procedural choreography, configurable appearance and lighting,
and a fixed recording-camera rig. Coaches, spectators, camera motion in the
recordings, and corrupt/unsynchronized input streams are outside this first
controlled stage. Ordinary self-occlusion and dancer-to-dancer obstruction are
still natural scene phenomena, not bad data.

This bounded update adds the **inspection layer**, not the whole room system.
It exports the current three-dancer motion into a native `.blend` with one extra
movable perspective camera. Existing capture/diagnostic cameras are preserved.
No training dataset is declared sufficient; no model is selected or installed.

The existing six-camera fixture includes orthographic test cameras and
truth-fitted shoe diagnostics. It is not a calibrated physical camera model.
The renderer uses Workbench preview shading. Room illumination experiments need
an explicit scene-lighting/render configuration in a subsequent step; simply
adding light objects to this preview is not a demonstrated lighting experiment.

## Representation and camera boundary

`data/occlusion_sequence.json` remains authoritative. The ordinary renderer and
inspection exporter share `render_scene.build_scene`, which is extracted from
the existing scene construction. The camera constructor, fixed camera parameters,
actor constructor, shoe surface model, and state updater remain unchanged.

For every source sample the exporter invokes the existing FK, active surfaces,
and `set_actor`. It stores sampled body transforms as native keyframes and the
exact sampled shoe vertices as native absolute shape keys. This is a derived
export boundary, like rendering PNGs, not a second simulator. There are no
frame-change handlers, drivers, executable text blocks, or auto-run scripts in
the saved file. Geometry between source samples is native preview interpolation;
only the original sample frames have canonical-geometry checks.

The extra `inspection_camera` has a separate perspective lens and is selected
as the active viewport camera. It is deliberately privileged, initially fitted
to the scene, and is not registered as an observer input or labeled capture view.
Moving it does not move the recording cameras. Other scene objects have
selection/transform locks against accidental editing. These locks are UI aids,
not immutable storage or an authorization barrier.

The inspection scene's active render resolution serves the inspector. Individual
capture resolutions remain recorded per camera in the report. Do not render
training data from this disposable `.blend` or assume switching active cameras
also selects that camera's original resolution. The canonical capture renderer
continues to control its own per-camera settings.

## Files

Replaced, with a guarded backup:

- `src/render_scene.py`: extract its existing scene construction into the shared
  `build_scene`; capture loop, cameras, surface queries and annotation contracts
  remain on the existing path.

Added:

- `src/inspection_scene.py`
- `tests/test_inspection_scene.py`
- `docs/step30_inspection.md`

Existing JSON, PNGs, reports, videos and `.blend` files are not overwritten by
installation. A new export name refuses occupied outputs. A failed export can
leave a `.blend` without a verified report; that is not successful acceptance.
Use a new name for a deliberate retry and retain the failed log.

## Install and export

From the project root:

```bash
python3 ~/Downloads/dancemotion_step30_inspection.py --apply

blender --factory-startup -b -t 2 --python-exit-code 1 \
  --python src/inspection_scene.py -- \
  data/occlusion_sequence.json \
  --reference-observations data/occlusion_sequence_observations.json \
  --output-name inspection_step30
```

No frame images are rendered by this command and no surface-ray collection is
rerun. `INSPECTION_BAKE` and `INSPECTION_READBACK_CHECK` provide flushed progress.
The exporter saves, reopens the native file with script auto-execution disabled,
and checks the evaluated geometry at every source sample without resetting it
from truth during verification. It also compares the fixed cameras against the
existing observations and tests moving the inspector independently.

Expected final marker (only after the native checks actually pass):

```text
INSPECTION_SCENE_VERIFIED
```

Outputs:

```text
scenes/inspection_step30.blend
data/inspection_step30_report.json
```

## Operator inspection

```bash
blender scenes/inspection_step30.blend
```

The saved view should start through `inspection_camera`. With the pointer over
the 3D view, Space plays/pauses; dragging the timeline scrubs. Numpad 0 toggles
camera view. In camera view, Camera to View is enabled: use normal middle-mouse
orbit, Shift+middle-mouse pan, and zoom navigation to reposition the inspector.
View > Navigation > Walk Navigation is an alternative. Auto Keying is disabled.

Inspect the moving shoes, not just the body. Orbit to a side view and check that
heels rise/return while the anchored toe region stays planted. Move around the
occluded pair to inspect their depth arrangement. No inference model participates.
GUI input handling, navigation comfort and interactive playback rate are operator
checks; headless numeric checks do not establish them.

Return the terminal output, `data/inspection_step30_report.json`, and one
screenshot from a moved inspection viewpoint. On failure return the error/log;
do not remove or loosen a failed geometry assertion.

## Evidence status at delivery

The bundled pure tests exercise input contracts, source-sample geometry, camera
reference rejection, one-through-ten actor planning, and the shared construction
boundary. They do not execute Blender. Native Blender and GUI tests are NOT
claimed as completed in the assistant workspace. The command above is the next
local acceptance step. Passing ten-person planning tests does not establish a
working ten-person room, interactive throughput, camera coverage, or dance variety.

## Next stage, after inspection works

Define one box-room specification with a fixed camera-rig specification, actor
instances, explicit choreography parameters and a reproducible lighting setup.
Choose room dimensions and capture framing together so one through ten dancers
use the same recording rig rather than silently refitting the cameras per count.
Keep the old fixtures as regressions. Separate inspection camera state from
recording-camera state in that specification.

Implement one-to-ten instances using the same rig and surface path. Then expand
procedural choreography and lighting/appearance variation. Retain scene integrity
checks throughout. Training, held-out model evaluation, pretraining provenance,
and RTX PRO resource planning follow usable stage variability and declared
observer inputs/outputs—not the existence of six interface sample images.

## Blender references

The implementation targets the already installed Blender 5.0.1, without updating it.

- Camera navigation: https://docs.blender.org/manual/en/5.0/editors/3dview/navigate/camera_view.html
- Absolute shape-key evaluation: https://docs.blender.org/api/5.0/bpy.types.Key.html
- Shape-key data: https://docs.blender.org/api/5.0/bpy.types.ShapeKey.html
