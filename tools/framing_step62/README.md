# DanceMotion Step 62 — partial and empty camera framing

## Run on codiserver

Preserve all accepted outputs. Save `DanceMotion-Step62-Partial-Empty-Views.zip`
under `~/Downloads/`, then run from `~/Projects/DanceMotion`:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
test -f "$HOME/Downloads/DanceMotion-Step62-Partial-Empty-Views.zip"
test ! -L tools
mkdir tools/framing_step62
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step62-Partial-Empty-Views.zip" \
  tools/framing_step62
log="$(mktemp data/framing_step62_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"
bash tools/framing_step62/run.sh 2>&1 | tee "$log"
SH
```

Existing Python and Blender **5.0.1** only. No dependency or driver installation,
model download, physics integration, motion rebuild, lighting change or `.blend`
save. The four new PNGs are real native captures, not crops/warps of old images.

New tool/output directories must be unused. Do not remove an occupied output to
force a rerun. Open the completed page instead. Logs use unique filenames.

## Intended result

The same two dancers continue their original motion while a new camera pans
away from them and returns. At every selected timestamp a real image exists.
An image containing no direct body geometry is not a missing camera input.
Complete world pose/identity remains supervisor truth, not inferred evidence.

| Original frame | Nominal time | Intended body-frustum relation |
|---|---:|---|
| 701 | 7.00 s | Both full |
| 737 | 7.36 s | Nearer dancer partly cut; farther dancer outside |
| 749 | 7.48 s | Both entirely outside the camera frustum |
| 797 | 7.96 s | Both full again |

Exact original timestamps are retained, not replaced by these rounded values.
Four new views plus sixteen matching fixed views give **20 observations across
five streams at four world times**. This is a four-still smoke test, not a video.
It creates 256 joint-ray records and 3,312 sampled surface-ray records for the
new views; original fixed-view labels and evidence are referenced unchanged.

## Camera path and scope

`camera_framing_001` remains at `[4, -4, 2.2]` metres. It looks toward `[0, 0, 1]`
initially and finally; the away target rotates the initial horizontal look
vector by 62 degrees about world Z. The optics remain 20 mm, 1280 x 720, with
the accepted sensor settings and clipping range. There is no zoom or recentering
on a dancer.

The recorded pose knots correspond to frames 701, 717, 749, 757, 781 and 797.
Location and look-at target use one smooth quintic interpolation, preserving
stationary intervals. Framing and camera-center clearance are checked at the
same 25 saved instants as the existing excerpts. This is deliberately a short
synthetic stress fixture, not a realistic handheld-speed qualification or
continuous swept-volume certificate.

This first framing extension keeps actor geometry in the camera's forward
half-space. Off-image finite coordinates are retained unchanged. Behind-camera
and focal-plane targets still stop the capture, rather than receiving invented
pixels. Arbitrary 360-degree pans and nullable behind-camera projections are
not established by this test.

## Architectural change: measure framing, separately enforce experiment requirements

The old capture conflated two distinct facts:

- whether an observation/label is geometrically correct; and
- whether an experiment requires every dancer to be fully framed.

The versioned `dancemotion.capture_camera_request.v2` keeps camera geometry
separate from explicit `framing_requirements`, a map of added camera IDs to
required full-body normalized margins. An empty map makes no full-body promise
for added cameras. It does not disable pose, scene, projection, clearance or
file-integrity checks.

All original fixed cameras retain the strict 3% full-body contract. Historical
v1 requests also retain their original strict contract. Historical fixed-target
translation inputs are decoded into the same location/target pose knots used
by the new request. There is one camera evaluator and one capture loop.

Only these three inspected files are replaced, after staged tests and exact backups:

```
tools/capture_step40/capture.py
tools/capture_step40/capture_core.py
tools/capture_step40/capture_cameras.py
```

Full readable before/after files ship under `fixtures/` and `payload/`. The
installation receipt is `data/step62_framing_installation.json`; backups are
under `data/source_backups/step62-camera-domain-...`. Unknown edits and mixed
installations are refused. Replacements use per-file guarding and best-effort
rollback, not an atomic multi-file transaction or concurrent-writer lock.

Earlier checkpoint bootstraps pin historical source hashes. Do not rerun those
old installers over this migration. Their accepted artifacts are unchanged;
legacy capture/sequence contract tests still run unchanged in the staged check.
The new workflow binds its explicit migration instead of editing old receipts.

No existing tests, observation readers, temporal reader, intersector, source
motion, original cameras, body models, shader settings, or prior index is replaced.
The new native camera is disposable and is not saved into the accepted scene.

## Whole-mesh framing is not a sparse-point visibility guess

The geometry check transforms **every actual evaluated actor triangle** to
camera coordinates and clips it against all six pinhole frustum planes. A
large triangle crossing the image is detected even if all its vertices and
all skeleton joints are outside. Closed-frustum boundary contact is not
accepted as proof of an empty view.

At the empty sample, no direct actor triangle may intersect the frustum.
At the partial sample, an actor must genuinely have both inside and outside
vertices and positive-area triangles intersecting the frustum. The full samples
must retain at least the existing 3% image-edge margin.

This is direct geometric containment/intersection, not anatomical visibility,
detection confidence, rendered pixel coverage or visible-body-area fraction.
A looking-away image can still contain shadows or other indirect cues about
an offscreen body. The label does not claim absence of all visual information.

The same Step54/59 surface code records `outside_camera_domain` / `outside_image`
for out-of-frame sampled targets. It does not invent environmental blockers or
ray hits. Surfaces inside the image can separately be obstructed. All original
3D joints and canonical states remain present even when neither dancer is in
view. The original 1 micrometre geometry, 0.002 pixel projection and 1e-7 metre
surface-endpoint tolerances remain unchanged.

## Execution order

1. Check the package, accepted checkpoint, unused destinations, installed engine.
2. Stage independent copies (no hardlinks) and run new and inherited tests.
3. Back up/install the three checked source files.
4. Qualify all 25 planned camera poses against retained native meshes.
5. Capture only four new RGB stills through the existing engine; do not save scene.
6. Recheck capture labels; measure new per-view ray and domain evidence.
7. Independently re-open files in another Python process, recompute geometry/rays,
   verify subset coverage and real input delivery, publish diagnostic and return ZIP.

Separate-process ray rechecking uses the same inherited intersection algorithm,
not a second independent ray algorithm. Mesh evidence must match the native
scene fingerprints recorded with each new image. No physics proxies are used.

Expected completion:

```
STEP62_CONTRACT_TESTS_PASS ...
STEP62_INSTALLATION_TESTS_PASS ...
STEP62_PREFLIGHT_PASS
STEP62_FRAMING_CONTRACT_INSTALLED
STEP62_COPIED_MESH_FRAMING_QUALIFIED path_samples=25 captures=4
CAPTURE_CAMERA_TRAJECTORY_NATIVE_VERIFIED samples=25
CAPTURE_RENDER 1/4 ...
...
SAMPLED_CAMERA_SMOKE_VERIFIED
STEP62_CAMERA_DOMAIN ...
STEP62_DOMAIN_AND_RAY_RECHECK ...
PARTIAL_EMPTY_VIEW_SMOKE_VERIFIED
STEP62_RETURN_PACKAGE_CREATED ...
```

Preflight tests explicitly use constructed colored new PNGs/native witnesses and
may print measurement markers. Those are not the subsequent native capture.

## Review

```bash
xdg-open ~/Projects/DanceMotion/renders/framing_step62/index.html
```

Choose **New view only**, then **Full framing / Partial framing / Looking away /
Returned framing**. Looking away must still show its original RGB image. By
contrast, **No selected views** removes the selected inputs. The complete
supervisor target remains available in both cases, without being presented as
observed image evidence.

Use joint-domain, surface-exposure or complete-pose overlays. Overlay geometry
is clipped by the image viewport for display only: stored coordinates are not
clamped. The projected-coordinate table includes every off-image joint. The
complete-target section includes both people at every timestamp. All training
PNGs remain unmarked.

All selected images must decode before the displayed timestamp and metadata
change. A failed decode retains the previous complete sample. Rapid seeks drop
obsolete display requests. There is no Play button because only four RGB
instants were captured. The page contains privileged supervision; do not feed
its HTML or overlay pixels to an image-only model.

## Outputs, return, and failures

```
data/framing_step62/                 # requests, geometry, indices, report
renders/framing_step62/index.html   # diagnostic
data/capture_step62_smoke/          # native four-image capture evidence
renders/capture_step62_smoke/       # four new original PNGs
data/framing_step62_return.zip      # new files + migration receipt/backups
```

Return the ZIP, unique setup log, and your four-view-state observation. Early
failures write `data/framing_step62_preflight_failure.<unique>.json` without
reserving the output directory. Execution failures preserve partial outputs and
write `data/framing_step62/failure.json`; native capture may separately write
`data/capture_step62_smoke/failure.json`. Keep all failed evidence. The printed
path and log are authoritative.

After a completed run, read-only rechecking (not rendering) is:

```bash
python3 -B tools/framing_step62/dm62_verify.py --project . --check-only
```

## Execution boundary

The delivered validation record separates actual source/geometry computations,
constructed image/native-witness tests and browser checks from native execution.
Blender/bpy is not available in the assistant workspace. The new four views must
be rendered and visually accepted locally. No learned camera estimation,
association, tracking, hidden-pose completion, fusion, multi-room operation, or
training readiness is claimed by this step.
