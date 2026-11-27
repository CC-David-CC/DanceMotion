# DanceMotion Step 40 — fixed-camera geometric capture smoke test

## Goal

Render **three original recorded samples through all four fixed room cameras**:
12 untouched RGB PNGs, with camera calibration, original source times, persistent
simulator identity, canonical 3D joint centers, and their projected 2D coordinates.
This exercises recording and labeling, not perception or training readiness.

The input is the accepted Step 39 `.blend` and its hash-bound report/source. No
scene reconstruction, animation rebake, physics stepping or target substitution
occurs. The tool reuses the installed FK, body/shoe auditor, room/camera checker,
lighting checker and evaluated-scene snapshot function. It does not replace any
existing `src/`, `tests/`, `docs/`, simulator or viewer file.

## Run on codiserver

Save `DanceMotion-Step40-Fixed-Camera-Capture.zip` in `~/Downloads/`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step40-Fixed-Camera-Capture.zip"
test ! -L tools
mkdir tools/capture_step40
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step40-Fixed-Camera-Capture.zip" \
  tools/capture_step40

bash tools/capture_step40/run.sh \
  2>&1 | tee data/capture_step40_setup.log
SH
```

The tool directory and `data/capture_step40`, `renders/capture_step40` outputs
must be unused. Do not delete or overwrite an earlier run to force a retry. The
script uses the installed `python3` and Blender 5.0.1. There is no dependency
installation, networking, GPU assignment, model download or MuJoCo invocation.
Blender uses the existing EEVEE engine; `-t 2` is retained from the prior commands.

Only one writer should use the output name. Ordinary, non-symlink project paths
are required. Validation detects changed inputs; it is not a filesystem lock or
a security guarantee against a concurrently malicious writer.

## Sample and camera selection

| Blender/source frame | Nominal time | Purpose |
|---:|---:|---|
| 301 | 3.0 s | Elbows bent |
| 551 | 5.5 s | Raised-arm portion |
| 1101 | 11.0 s | Returning to the rest target |

The exact floating-point `time_seconds` is copied from the recording, not replaced
by the rounded values above. On the supplied run those values are
`2.9999999999997806`, `5.500000000000171`, and `10.999999999999343`.
Frame numbers remain 301, 551 and 1101; they are never renumbered to 1, 2, 3.
All three are original 100 Hz samples, not interpolated times.

Cameras: `room_NE`, `room_NW`, `room_SW`, `room_SE`. Each remains **1280 × 720**, with
the exact saved pose and lens/sensor settings. The independently movable
`inspection_camera` is deliberately excluded. The ten-person room framing is
retained even though this recording has one dancer: no crop, automatic zoom or
camera refit is used to make that dancer larger.

The existing light, World, materials, room and recorded movement remain unchanged.
Capture-only settings are explicit: 128 EEVEE render samples, shadow rays 4,
shadow steps 8, 8-bit RGB PNG, full image frame and square pixels. Motion blur,
depth of field, render borders/cropping, compositing, sequencing and multiview are
disabled or rejected as appropriate for this instantaneous ideal-camera test.
Existing color management is recorded and held unchanged. These settings are not
saved back into the `.blend`.

## Progress and output

Expected milestones:

```text
STEP40_CONTRACT_TESTS_PASS
STEP40_CHECK_VERIFIED_INPUTS
STEP40_LOAD_EXISTING_ANIMATION_NO_BAKE
BOX_STAGE_CAMERA_CHECK ...
STEP40_SAMPLE frame=301 ...
STEP40_RENDER 1/12 ...
STEP40_IMAGE_SAVED 1/12 ...
...
FIXED_CAMERA_CAPTURE_RENDERED
STEP40_INDEPENDENT_FILE_AND_GEOMETRY_VERIFICATION
FIXED_CAMERA_SMOKE_VERIFIED
Images: 12 | Joint projections: 384 | Unique 3D joints: 96
CAPTURE_RETURN_PACKAGE_CREATED .../data/capture_step40_return.zip
```

Outputs:

```text
renders/capture_step40/room_NE_000301.png
renders/capture_step40/...                       # 12 original PNGs total
renders/capture_step40/index.html                # separate overlay viewer

data/capture_step40/annotations.json             # normalized capture manifest
data/capture_step40/report.json                  # verification summary
data/capture_step40_return.zip                   # the above 15 files
```

`annotations.json` keeps calibration once per camera and 3D truth once per source
sample; each image references those records by `camera_id` and `source_frame` and
contains the person ID and 2D projections. There is no separate, independently
maintained body state for each camera. Native rendering/geometry witnesses and
file digests are also recorded. The report is published only after all 12 images
and their complete Cartesian camera/time coverage verify.

Open the independent diagnostic viewer:

```bash
xdg-open ~/Projects/DanceMotion/renders/capture_step40/index.html
```

The full unmodified image is shown in every panel. A checkbox switches geometric
joint/skeleton overlays on or off. The original PNGs contain **no overlays**.
There is no external JavaScript, server, CDN or network requirement. An original
PNG link permits viewing at full resolution. Overlay points include hidden
joint centers and must not be interpreted as visible surface landmarks.

Return `data/capture_step40_return.zip` and the terminal output. The archive
preserves project-relative paths so the extracted HTML still finds its images.
There is no need to upload the large `.blend`, the full source JSON, the virtual
environment or all earlier experiments.

## Coordinate and annotation contract

World coordinates retain the canonical right-handed frame: X right, Y forward,
Z up, in meters. `canonical_state` preserves the exact recorded root and
parent-relative `(w,x,y,z)` rotations. `joints_world_m` is derived by the existing
FK function, with no floor alignment or retargeting.

Calibration contains the original native camera signature, the pinhole intrinsic
matrix `K`, and `world_to_camera_cv_4x4`. The latter converts world coordinates to
camera axes **X right, Y down, Z forward**. Apply the 4×4 transform to `[X,Y,Z,1]`,
then project the first three components using `K` and divide by camera Z.
`camera_depth_m` is this camera Z, not Euclidean range.

Image coordinates are continuous and originate at the **top-left image edge**.
The center of pixel column i, row j is `(i+0.5,j+0.5)`. This is not the convention
in which that pixel center is `(i,j)`; a consumer using the latter must account
for the half-pixel boundary. No conversion is hidden in these labels.

`in_image` means only `0 <= u < width` and `0 <= v < height`. `within_clip` means
only that depth is within the camera's near/far interval. Neither is visibility.
The capture explicitly states:

```text
label_kind = simulator_geometric_ground_truth
visibility = not_evaluated
identity = simulator_supplied
```

There are no confidence, detector, tracker, visible-landmark, occlusion, instance
segmentation, depth-image or learned-observer labels. Geometry projects an
internal joint even if the image cannot reveal it. The source's physical-model
and articulated-shoe approximations remain unchanged.

## Verification boundaries

Before opening Blender, the tool checks installed module hashes, the complete
recording-to-source relationship, the accepted inspection report, and the
existing `.blend` hash. It rejects incomplete or mismatched inputs. The original
file contents are checked again after capture.

In Blender it evaluates only the three selected samples, reusing the current
native body/shoe audit at **1e-6 m**. Room structure and fixed perspective cameras
are checked with the existing room helper. Capture reads the baked animation;
it never calls a pose setter, builder or bake function to make it match truth.

For each of the 384 joint/image projections, the exported calibration projection
is compared with Blender's `world_to_camera_view` conversion and, independently,
with the existing source-defined ideal room-camera math. The inherited native
projection tolerance remains **0.002 px**. Before and after each render, the
selected camera/time, evaluated mesh/camera snapshot, lighting and render settings
must remain unchanged. Stored image dimensions, CRCs, full bounded PNG pixel-stream
decompression and SHA-256 are validated.

A separate standard-Python verifier rereads the original source and emitted
annotation/image files. Exact recorded states and timestamps must match; derived
FK values have a roundoff-only `1e-10 m` comparison budget and derived pixel labels
`1e-8 px`. These are separate from the native Blender tolerances. Native geometry
and projection witnesses are checked, not independently rerendered. A hash binds
artifacts; it is not proof that an untrusted renderer actually depicted them.

A success report establishes this **sparse geometric capture contract**. It does
not establish image quality, anatomical validity, visibility, real-world camera
calibration, inference accuracy, enough training data, or full-sequence capture.

## Failure and recovery

On failure the command stops. Keep the setup log and all partial outputs. A Python
exception after output creation writes `data/capture_step40/failure.json` when
possible. A native crash or forced termination may leave only the log and partial
PNGs. No success report is created for missing images.

After a diagnosed interruption **following** `FIXED_CAMERA_CAPTURE_RENDERED`
(with complete `annotations.json`, HTML and all PNGs), the read-only verifier can
be run without rendering again, provided `report.json` does not already exist:

```bash
python3 -B tools/capture_step40/verify.py \
  --project . --output-name capture_step40 --bundle
```

This is the same verifier used by `run.sh`, not an alternate acceptance path.
Do not change labels, tolerances, cameras or source files to obtain a pass.
For a deliberately new attempt use a fresh explicit `--output-name` on both
`capture.py` and `verify.py`; do not erase the original failure evidence.

## Package validation

The accompanying assistant validation separates tests on constructed PNG/native
witnesses, calculations on the actual supplied recording, and native execution.
Blender and `bpy` are unavailable in the assistant workspace; no Step 40 images
have been rendered there. Local execution on codiserver is the native acceptance
step, not a rerun of an already proven render. No fabricated rendered images are
included in this package.

Relevant primary interfaces: Blender `bpy_extras.object_utils.world_to_camera_view`
(normalized bottom-left coordinates converted once to the documented top-left
convention), `bpy.ops.render.render`, and evaluated object geometry. The pipeline
uses the installed project functions rather than introducing a second renderer.
