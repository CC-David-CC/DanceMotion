# DanceMotion Step 53 — lighting-only image/label comparison

The ten-person native scene and twelve-image smoke capture are the accepted
checkpoint. This experiment holds the recording, poses, identities, placements,
room surfaces, camera calibration, sample selection, materials, exposure and image
format fixed. Only an explicitly declared ceiling/world illumination specification
changes. No simulated motion, coupled group physics, visibility labels, training
or learned-observer evaluation is added.

## Fixed scope

Reuse `data/physics_step52_ten.json`, its accepted native readback report, and
`scenes/physics_step52_ten_inspection.blend`. The animation is not rebuilt or saved.
The same three source frames (401, 751, 1101) are used through all four fixed cameras.
The original exact times are retained, not replaced with rounded display times.

| Condition | Ceiling area fixtures | Fixture size | World strength | Images |
|---|---|---|---|---|
| `single_small` | One, 1,000 W | 0.25 m | 0 | Reuse 12 accepted PNGs |
| `single_soft` | One at the same position, 1,000 W | 4 m | 0 | Render 12 new PNGs |
| `neutral` | Four existing ceiling positions, 1,000 W each | 4 m | 0.08 | Render 12 new PNGs |

These are the existing `stage_lighting.lighting_spec` definitions, not additional
lights created by a second renderer. Sizes and power values are engineering scene
parameters, not calibrated real-room photometry. The neutral recipe intentionally
changes fixture count and world illumination as well as area size; it is a
lighting-setup comparison, not a single-parameter causal experiment.

There are 36 comparison images, of which only 24 are new renders. Each image has
10 simulator IDs and 320 joint projections. Each condition has 3,840 projection
records; the underlying 12 camera/time geometric label sets are identical. Lighting
variants are NOT new physical performances or independent motion examples.

## Run on codiserver

Save `DanceMotion-Step53-Lighting-Comparison.zip` in `~/Downloads/` and run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step53-Lighting-Comparison.zip"
test ! -L tools
mkdir tools/capture_step53

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step53-Lighting-Comparison.zip" \
  tools/capture_step53

log="$(mktemp data/capture_step53_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"
bash tools/capture_step53/run.sh 2>&1 | tee "$log"
SH
```

Use the existing Python and Blender 5.0.1 on codiserver. The package installs no
Python dependencies, render engine, driver, or models, and does not assign a new
GPU. The new tool and output paths must be unused. Do not remove prior outputs to
bypass an occupied-output guard. Keep the ten-person sources, original PNGs and
receipts, earlier recording inputs, and the existing capture contract tests.

Only one writer is supported. Source backups and input hashes detect ordinary
changes; this is not an atomic filesystem transaction or adversarial-writer lock.

## One capture pipeline, an explicit illumination input

The source recording's stage is immutable. The new optional capture-time lighting
request is separate data, bound to the source and native report hashes. Source
illumination remains the default when no request is supplied. Historical captures
retain their original v2 contract. A declared lighting capture uses a v3 contract
with a request file, full effective lighting specification, and native witnesses.
The geometric label calculation and conventions are unchanged.

Backed-up replacements:

```
tools/capture_step40/capture.py
tools/capture_step40/capture_core.py
tools/capture_step40/verify.py
```

Addition:

```
tools/capture_step40/capture_lighting.py
```

The new helper delegates light creation and checking to the existing
`stage_scene.apply_lighting` / `verify_lighting`. It has no render loop, actor
builder, pose setter, scene saver or simulator. The existing capture loop renders
both lighting variants, and the existing standalone verifier checks each output.
The source importer, geometry, animation baker, camera rig, schedules, controllers,
existing tests and renderer helpers in `src/` remain untouched.

The adapter checks baseline light settings before applying a request. It compares
all selected evaluated nonlighting geometry/camera snapshots and assigned material
node values before and after the light replacement, then rechecks them through
rendering. Only the established Principled/Material Output shader graph is in scope;
unknown or animated materials stop rather than silently escape the invariant.

Before/after native light observations are included per image. The comparison
requires exactly the declared recipes, equal exposure/color settings, identical
person states, identities, provenance, camera calibration and projections, and
matching evaluated scene snapshots across all three conditions. Every input file
is rehashed, and no `.blend` is saved.

The old 1 micrometre geometry and 0.002 pixel native projection tolerances remain.
These measure implementation agreement, not human anatomical or learned tracking
accuracy. Explicitly hidden joint centers remain projected; visibility is not
inferred from these labels or their apparent brightness.

## Expected progress

```
STEP53_PREREQUISITES_CHECKED
STEP53_PREFLIGHT ...
STEP53_PREFLIGHT_PASS
STEP53_LIGHTING_BOUNDARY_INSTALLED
STEP53_BASELINE_REUSED images=12 poses_unchanged=True
STEP53_CAPTURE_CONDITION single_soft
CAPTURE_LIGHTING_ONLY_VERIFIED id=single_soft samples=3
CAPTURE_RENDER 1/12 ...
...
FIXED_CAMERA_SMOKE_VERIFIED
STEP53_CAPTURE_CONDITION neutral
CAPTURE_LIGHTING_ONLY_VERIFIED id=neutral samples=3
...
FIXED_CAMERA_SMOKE_VERIFIED
STEP53_PIXEL_COMPARISON 1/12
...
LIGHTING_IMAGE_LABEL_COMPARISON_VERIFIED
STEP53_RETURN_PACKAGE_CREATED .../data/lighting_step53_return.zip
```

Inherited STEP40 messages come from the shared capture engine. The exact decoded
RGB8 pixel buffers, not just PNG file hashes, must differ for each compared lighting
pair. This establishes changed image output, not good exposure, useful shadow
variation, human realism or training readiness. Visual acceptance remains yours.

The successful old images are not rendered again. There is no new temporal
sequence, so there is no new video player or simulation replay command.

## Inspect and return

After `LIGHTING_IMAGE_LABEL_COMPARISON_VERIFIED`:

```bash
xdg-open ~/Projects/DanceMotion/renders/lighting_step53/index.html
```

Each row holds one original camera and timestamp. Its three columns compare the
accepted small light, a larger soft light, and broad room lighting. Toggle the
same geometric overlay on and off. Check that body/pose placement stays fixed
while lighting appearance changes. Original PNGs remain unmarked and accessible.
The HTML only references local images; it needs no server or network.

Return `data/lighting_step53_return.zip`, the uniquely named setup log, and your
visual observation. No new Blender file or fresh physics recording is expected.
On a stop, preserve all partial outputs and send the log with
`data/lighting_step53/failure.json`, and the variant capture's `failure.json` when
present. Pre-output failures cannot create a failure sidecar. Do not rerun into an
occupied destination, alter old success receipts, or weaken a failed check.

## Validation boundary

The external validation report lists the tests executed in the assistant workspace.
The contract suite uses the actual supplied motion source and camera calibration,
but deliberately constructed native-file/light witnesses and blank colored PNGs.
Those are not new Blender renders. Native execution is performed on codiserver.
The still/sequence/export predecessor tests are retained unchanged.

No repaired fall impact, interacting group physics, temporal lighting animation,
material variation, segmentation, learned visibility, model training or sim-to-real
robustness is established by this experiment.

Primary API references for the reused Blender light adapter:
https://docs.blender.org/api/5.0/bpy.types.Light.html
https://docs.blender.org/api/5.0/bpy.types.AreaLight.html
