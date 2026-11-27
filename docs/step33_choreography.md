# DanceMotion Step 33 — a bounded upper-body phrase

## Observable result

An eight-second, 192-sample scene at 24 fps. One through ten dancers bend their
elbows, raise/sweep their arms, turn their upper bodies in both directions,
raise the hands above shoulder height, and return to the starting pose. The
existing four-second flat–demi-pointe–flat lower-body sequence repeats twice.
The 16 × 12 × 4 m room, actor slots, four recording cameras, body rig, surface
geometry and lighting controls are unchanged.

This is a new authored phrase, not a general choreography library, human motion
capture, biomechanical model, training dataset or trained observer.

## One motion representation and one export path

`upper_phrase.py` is an authoring compiler. Its output is the existing
`dancemotion.scene.v1` per-frame root position and parent-relative quaternions.
The renderer and native exporter receive those states normally; they do not
know how to perform the phrase themselves. No new skeleton, Blender-only
animation law, handler, driver or rendering backend is introduced.

The lower-body template owns root translation and the original ankle/MTP
rotations. The upper phrase owns exactly six disjoint joints: lumbar, thoracic,
left/right shoulder and left/right elbow. Changing the lumbar/thoracic branches
does not change the pelvis/leg branches. Tests compare the complete shoe meshes
and all lower-body joint positions/orientations against the repeated original.

Scalar angle controls interpolate with a quintic smoothstep at each phrase
boundary. First and second derivatives vanish at those boundaries (C2); jerk
need not be continuous. Controls are expressed in the existing rig's axes, not
clinically defined anatomical angles. The elbow axis is perpendicular to this
prototype's diagonal rest forearm. Shoulder rotations use the documented order
of forward sweep followed in quaternion composition by lift. Torso yaw is split
60/40 across lumbar/thoracic, with a small thoracic side bend.

The recipe contains the authored key poses, timing and per-person assignments.
It is validated as a bounded named family, not arbitrary user-edited motion.
These recipes compile to authoritative samples; they are not a second editable
truth source after compilation. To change a recipe, regenerate its samples.
The existing per-person `intent_label` continues to describe FOOT state only.

## Arrangements

`--arrangement unison`: same full-body phrase timing for all dancers.

`--arrangement staggered`: the same upper phrase delayed by 0, 8 or 16 samples;
three inherited lower-body phases are also used.

`--arrangement varied`: the same phase groups, amplitudes of 0.80–1.00, and
alternating torso-turn direction. At ten people these make ten distinct
parameter combinations. They are variations of ONE phrase, not ten dance styles.
Counts 1–10 use stable prefixes of the ten-person assignments and positions.
Neither camera poses nor existing IDs are repositioned when count changes.

## Architectural correction

The prior room validator combined general floor/framing/separation checks with
an exact comparison against one specific heel-rise fixture. That made the
fixture the definition of valid room motion. Step 33 separates these duties:

- `compare_prescribed_samples`: exact declared-recipe timing/state consistency.
- `analyze_geometry`: shared constant-population, planted-foot room checks.
- `analyze_phrase`: additional motion coverage, sampled derivatives, bone-length
  and scoped upper-body capsule-clearance measurements.

The old model retains its exact recipe and every original test, unchanged. The
new model uses the same general room checks and the same Blender path. Model
selection is a declared authoring distinction, not a bypass around integrity.
Future stepping will need explicit contact schedules; it must not disable the
planted-contact check to disguise sliding.

## Geometry and scope of checks

At every emitted sample, general checks cover floor clearance, four persistent
shoe-material anchors per person, enclosing-box actor separation, room/wall
containment and the unchanged four-camera framing/clipping constraints.

The phrase-specific check covers 95 capsule pairs per person: upper arms,
forearms, hand links and palm pads against the torso/head/pelvis proxies, plus
the opposite arm. It excludes connected same-arm links and collarbone attachment
regions. Conservative AABB lower bounds prune only pairs that cannot improve
the current exact minimum. Tests compare this to an exhaustive pair search.
This is not complete self-collision, shoe-mesh intersection, or continuous-time
collision certification. The report does not claim force-bearing support,
balance, anatomical realism or physically valid dance.

The report also measures sampled joint speed and quaternion steps, wrist motion,
shoulder-axis turning and loop endpoint agreement. These are construction
checks, not model-performance evaluation. Deterministic comparison against the
same authoring generator is not independent proof that its design is correct.

## Files and preservation

Backed-up replacements:

- `src/box_stage.py`: separates prescription matching and shared scene geometry.
- `src/inspection_scene.py`: adds an explicit saved viewport preference and
  updates the room report wording; original baking/readback geometry is reused.

Additions:

- `src/upper_phrase.py`
- `tests/test_upper_phrase.py`
- `docs/step33_choreography.md`

All existing tests, renderer, rig, shoes, stage adapter, lighting definitions,
old JSON, reports, PNGs, videos and `.blend` files remain unchanged. No dependency
installation, network use, model weights, sudo, GPU allocation or training.

The installer checks captured dependency/source hashes, runs preflight in a
scratch copy, backs up both changed files and installs complete modules. New
files use create-only publication. Existing-file replacement is guarded before
each write, not a filesystem compare-and-swap. The multi-file operation is not
atomic. Do not edit concurrently. Failures use hash-guarded best-effort rollback,
preserving any conflicting subsequent edits. The checkpoint records the result.

## Run on codiserver

Save `dancemotion_step33_choreography.py` in `~/Downloads/`.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

python3 ~/Downloads/dancemotion_step33_choreography.py --apply

python3 src/upper_phrase.py \
  --people 10 --arrangement varied --lighting single_small \
  --output-name phrase_step33

blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python src/inspection_scene.py -- \
  data/phrase_step33.json \
  --output-name phrase_step33_inspection \
  --viewport-shading rendered \
  2>&1 | tee data/phrase_step33_inspection.log
SH
```

Expected markers, only if the corresponding checks pass:

```text
STEP33_CHOREOGRAPHY_INSTALLED
UPPER_PHRASE_SOURCE_VERIFIED
...
INSPECTION_VIEWPORT_VERIFIED RENDERED
BOX_STAGE_NATIVE_VERIFIED
INSPECTION_SCENE_VERIFIED
```

Then open:

```bash
cd ~/Projects/DanceMotion
blender scenes/phrase_step33_inspection.blend
```

The supplied command selects `--viewport-shading rendered` explicitly, so the
saved file should open with scene lighting/shadows instead of Solid preview.
The general exporter still permits `solid` for low-cost navigation; viewing mode
is not a lighting preset. Saved settings are rechecked after native file reopen
with UI loading enabled and executable file scripts disabled. GUI throughput
and actual image appearance remain operator checks.

This builds a new native animation and audits its 192 original samples. It does
not render an image sequence or generate perspective sensor annotations. The
old orthographic capture guard is unchanged. No new 2D/3D observer is trained.

The export uses the same native body-transform keys and absolute shoe shape keys
as before. Geometry between original sample times is Blender preview interpolation,
not additional canonical simulation truth. Runtime GUI edits are not authoritative
source edits, and this disposable `.blend` must not become the training source.

Outputs must have unused names. A failed export may leave partial files without
a successful report; preserve those and use a fresh output name for a deliberate
retry rather than overwriting evidence. Existing source/render collections are
not required to install this update; no old generated sequence is replaced.

## What to inspect and return

Play the 1–192 timeline, then scrub approximately frames 29, 49, 69, 89, 109,
129, 149 and 169 to examine the first dancer's preparation, raise, turns, high
reach and return. Other dancers begin later or use smaller amplitudes.

Check shoulders/elbows and torso turning, shoe attachment, planted forefeet,
neighboring dancers and moving shadows. Turn the view toward the front or side
with the independent inspector; leave recording cameras untouched. A short
screen recording is more informative than another still for this motion.

Return terminal output, `data/phrase_step33_math_report.json`,
`data/phrase_step33_inspection_report.json`, and a short recording or your visual
observations. On a native failure, return `data/phrase_step33_inspection.log`.
Do not weaken a failed geometry or coverage assertion.

## Evidence boundary

Pure tests and installer safety checks run in the assistant workspace. Blender
is not installed there; the next operator command is native acceptance, not a
repeat of a claimed successful Blender run. No physics, training, learned
reconstruction, real-person generalization or sufficient training dataset is
claimed. The source rig/body/lighting/camera definitions are unchanged.

Viewport API reference: Blender 5.0 `View3DShading`, including `type`,
`use_scene_lights_render`, and `use_scene_world_render`:
https://docs.blender.org/api/5.0/bpy.types.View3DShading.html
