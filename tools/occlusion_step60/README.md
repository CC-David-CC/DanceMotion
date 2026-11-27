# DanceMotion Step 60 — controlled cross-person occlusion

## Run
Keep all accepted outputs. Save the ZIP to `~/Downloads/`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
test -f "$HOME/Downloads/DanceMotion-Step60-Cross-Person-Occlusion.zip"
test ! -L tools
mkdir tools/occlusion_step60
python3 -m zipfile -e "$HOME/Downloads/DanceMotion-Step60-Cross-Person-Occlusion.zip" tools/occlusion_step60
log="$(mktemp data/occlusion_step60_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"
bash tools/occlusion_step60/run.sh 2>&1 | tee "$log"
SH
```

Existing Python and Blender **5.0.1** only. No installation, physics run, animation
bake, body placement edit, material edit, relighting, or `.blend` save. No existing
shared sources or accepted outputs are replaced. Output names must be unused.
The fixed-camera images and original moving-camera experiment remain unchanged.

## The path and locked acceptance condition

The new stream is `camera_occlusion_001`. It uses the accepted 20 mm optics and
1280 × 720 resolution. It looks at the fixed point `[0, 0, 1]` metres.

- Hold at `[-0.4, -4.5, 1.0]` from the stored frame-701 timestamp to frame 717.
- Translate smoothly to `[+0.4, -4.5, 1.0]` by frame 781, using the existing quintic curve.
- Hold there through frame 797. Exact recorded timestamps define all knots.

The new camera is lower and aligned along the two dancers' separation axis.
`dancer_001` is nearer; it can obstruct samples on `dancer_002` without body contact.
Only frames **701, 749, 797** receive new RGB: approximately **7.00, 7.48, 7.96 s**.
All 25 path samples are checked, but three images are not a continuous video.

Four **specific persistent material sample IDs**, frozen in `design.json`, must
all satisfy exposed → `occluded_other_dancer` → exposed. The middle first-hit
owner must be `dancer_001`, not another part of `dancer_002` or a numerical tie.
The blocker must be at least 5 cm in front of the target. A named fixed donor
must expose that same material sample at all three timestamps.

| Target part on dancer_002 | Fixed donor |
|---|---|
| right_knee_to_right_ankle | room_SE |
| chest_to_left_shoulder | room_SW |
| pelvis_volume | room_SW |
| lumbar_to_thoracic | room_SW |

The IDs are inherited triangle/barycentric material addresses, not new points
picked independently in each image. No target count is substituted for sample
identity. The recipe was deliberately designed using accepted world truth; it
is a curriculum fixture, not evidence of held-out generalization or learned
camera selection. All other samples retain their measured labels, including
self-obstruction and unresolved boundaries.

## Checks before rendering

The preflight rechecks bound source hashes and all 25 retained mesh snapshots.
It verifies the camera trajectory through the **existing** camera evaluator,
projector, sampled framing/clearance checks, and Step54/59 intersection code.
It checks the four transitions and remeasures the fixed donor evidence. A failed
condition stops **before** RGB work. Nothing relocates actors or adjusts labels
to rescue a failed path.

Saved-sample framing must retain the existing 3% margin and camera-center
clearance of 0.20 m. This does not certify swept camera volume or every instant
between saved states. There is no physical camera-holder model.

## Native capture and post-capture evidence

The existing `tools/capture_step40/capture.py` renders only three new views.
Its native path audit verifies the original scene/material/camera fingerprints
at all 25 timestamps, alongside sampled camera calibration and body geometry.
The independently run shared capture verifier checks images and projections.

The new first-surface/exposure pass uses the accepted **copied evaluated Blender
meshes**. Their fingerprints must equal those of the newly rendered scene.
It does not re-extract meshes or use MuJoCo collision proxies. It measures
**192 joint rays and 2,484 material-point rays** for the three new views.
The 12 matching fixed images and their existing Step59 exposure evidence are
reused. A separate process recomputes new measurements and the locked acceptance
condition using the actual recorded camera calibration. Both passes use the
same inherited ray algorithm, not two independent algorithms.

The original **1 µm geometry**, **0.002 pixel projection**, and **1e-7 m surface
endpoint** tolerances remain. The new camera retains the existing 2e-6 native
pose-component tolerance. No silhouette, endpoint, or body geometry is nudged.

## Same observation and supervision interface

The new catalog contains **15 observations in five streams at three times**:
12 fixed observations (unchanged IDs/bytes/targets) and three observations from
the new camera. It excludes the preceding `camera_mobile_001` experiment from
this comparison without deleting or rewriting that experiment.

The unchanged Step55 Catalog, Step56 TemporalReader and Step59 Supervisor handle
this catalog. The three complete world targets are the original two-person
targets; camera changes do not create different motion. Camera calibration,
identities, poses and exposure evidence remain supervisor-only. Image-only
inputs still carry RGB, dimensions, permitted time and routing tokens.

Selecting only the new camera during blockage must show no exposure support for
the four locked samples. Adding the named donor supplies support **from that
donor**; it does not make the new camera see through the nearer dancer. Empty
selections supply no exposure. The complete hidden target remains unchanged.

Sparse exposure is not a dense segmentation mask, body-area fraction, anatomical
visibility, or photometric detectability. Exposing a surface does not directly
observe an internal joint. No learned completion, fusion or tracking runs.

## Output markers and inspection

```
STEP60_CONTRACT_TESTS_PASS ...
STEP60_COPIED_MESH_PATH_QUALIFIED locked_witnesses=4 sampled_poses=25
CAPTURE_CAMERA_TRAJECTORY_NATIVE_VERIFIED samples=25
CAPTURE_RENDER 1/3 ...
...
SAMPLED_CAMERA_SMOKE_VERIFIED
STEP60_MEASURED_NEW_VIEW ...
STEP60_NEAREST_HIT_RECHECK ...
CROSS_PERSON_OCCLUSION_SMOKE_VERIFIED
STEP60_RETURN_PACKAGE_CREATED ...
```

After completion:

```bash
xdg-open ~/Projects/DanceMotion/renders/occlusion_step60/index.html
```

Choose **Before overlap → During overlap → After overlap**. The default overlay
highlights only the four locked material witnesses. **New view only** should
show their green → magenta → green transition. **All views** includes fixed
cameras supplying evidence during blockage. Click points for their exact IDs,
classification and blocker. The table names each intended fixed donor and the
currently selected supporting cameras. **No views** must supply no evidence.
The complete skeleton display is explicitly privileged truth. Raw PNGs stay
unmarked. The page has no Play button because only three new timestamps exist.

Read-only recheck (remeasures rays, not rendering):

```bash
cd ~/Projects/DanceMotion
python3 -B tools/occlusion_step60/dm60_verify.py --project . --check-only
```

## Returns and failures

Return **`data/occlusion_step60_return.zip`**, the unique setup log, and the visual
observation. It contains the new three PNGs, capture annotations and witnesses,
new exposure records, indices and review page; prior files are hash-referenced.

Preflight stops write `data/occlusion_step60_preflight_failure.<unique-id>.json`
without reserving the output directory. Execution stops preserve partial files
and write `data/occlusion_step60/failure.json`; the shared capture may also write
`data/capture_step60_smoke/failure.json`. The exact path is printed. Preserve
partial outputs; do not delete them or rerun over an occupied destination.
An occupied-output guard precedes dependent work and does not overwrite old logs.

## Execution boundary

Tests use actual accepted meshes and poses plus deliberate corruptions and
explicitly constructed camera/image witnesses. Construction tests are not native
render evidence. Native Step60 rendering and visual acceptance still require
local execution on codiserver. The separate delivered validation record states
exactly what was executed in the assistant workspace.
