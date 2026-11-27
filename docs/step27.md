# DanceMotion Step 27 — a surface-consistent temporal sequence

Continue the human-operated workflow. The assistant supplies this bounded
implementation; David runs it on `codiserver`, inspects the images and video,
and returns evidence. This is an updater for the inspected Step 26 project.

## Result to earn

Render three persistent dancers performing staggered flat → demi-pointe → flat
motion, using the same 32-joint rig, 25 active body capsules, and two continuous
shoe meshes per person. The full fixture has 96 frames at 24 fps. Sample times
are 0 through 95/24 seconds; a consecutive 96-frame video lasts 4 seconds.

This is prescribed kinematics with geometric anchoring. It has no balance,
force solver, validated anatomical ranges, self-collision certification,
learned observer, or claim of physically valid dance. It uses procedural
motion, with no recorded human trajectories or human-pose weights.

## The design change

Holding root X/Y fixed while increasing ankle/MTP articulation would slide the
grounded forefoot about 0.062446 m. Floor clearance alone misses that error.
The new generator derives whole-body root X/Y from a persistent MTP underside
shoe vertex and checks the MTP and toe underside vertices on both feet against
their neutral world positions. These vertices are derived from the existing
shoe station layout (currently indices 57 and 69). Root Z still comes from
the existing active-surface placement. No rendered mesh or label is moved
independently to repair the result.

Each dancer starts at sample index 8, 16, or 24, rises over 24 intervals,
holds for 8 intervals, and lowers over 24 intervals. Quintic ramps have zero
velocity and acceleration at their endpoints; jerk is not continuous at the
joins. All dancers are flat at both ends of the clip.

CPU measurements from the generated fixture:

| Measurement | Value |
| --- | --- |
| Canonical person states | 288 |
| Root Y excursion | 0.0624460193 m |
| Root Z | 0.970 to 1.0480534703 m |
| Peak heel clearance | 0.1219492055 m |
| Maximum sampled root speed | 0.1894723797 m/s |
| Maximum sampled root acceleration | 0.5844068145 m/s² |
| Maximum sampled joint speed | 0.2297690101 m/s |
| Maximum sampled joint acceleration | 0.7086973602 m/s² |
| Material anchor drift | below 1e-9 m numerical tolerance |
| Active surface floor penetration | none beyond 1e-9 m numerical tolerance |

These are synthetic numerical consistency measurements. The report describes
finite-difference methods and separates material drift from changes in which
vertices tie for the lowest point. It does not measure tracking accuracy.

## What the updater changes

Only `src/render_scene.py` replaces an existing file. It now sets capsules and
shoes directly from each selected sample's FK state, then audits evaluated
Blender geometry. The old body-keyframe prepass provided no needed capability
because animated shoe playback in a saved `.blend` is still unimplemented.
No incorrect existing render is inferred merely from that architectural change.

Added files:

- `src/scene_contract.py`: shared frame clock, scene validation and surface specification.
- `src/make_releve_sequence.py`: procedural state generation and temporal mathematics report.
- `src/verify_releve_sequence.py`: source, FK, surface, framing, image and projection checks.
- `src/encode_releve_sequence.py`: complete-stream video export and FFprobe verification.
- `tests/test_scene_contract.py`, `tests/test_releve_sequence.py`,
  `tests/test_releve_observations.py`: new focused regression scripts.
- `docs/step27.md`: this operating guide.

The updater checks the uploaded baseline hashes and rejects conflicting edits.
It runs the 13 existing scripts plus the 3 new scripts in a temporary staged
copy. It preserves the static fixture and its tests. It records current Git
status when this project is a Git worktree, and writes a source backup and
manifest under `data/source_backups/step27-<UTC timestamp>/` before installation.
No Git initialization, commit, package installation, privilege change, network
transfer, or rendering is part of installation.

The update uses per-file replacement with best-effort rollback, not a
multi-file filesystem transaction. The backup manifest identifies original
files and newly added files. For recovery, restore the original renderer;
remove added files only after checking they still match the manifest's installed
hashes. Preserve later edits. An already-installed exact payload is recognized.

## 1. Install and run the small inspection render

Save the delivered updater as `~/Downloads/dancemotion_step27.py`.
Run this block from an ordinary terminal. It stops on a failed dependent step,
and prints the Blender log if rendering fails.

```bash
bash -e <<'SH'
cd ~/Projects/DanceMotion
python3 ~/Downloads/dancemotion_step27.py --apply
python3 src/make_releve_sequence.py
if ! blender -b -t 2 --python-exit-code 1 \
  --python src/render_scene.py -- data/releve_sequence.json \
  --frames 1,37,73 --output-name releve_smoke \
  > data/releve_smoke.log 2>&1
then
  cat data/releve_smoke.log
  exit 1
fi
python3 src/verify_releve_sequence.py data/releve_smoke_observations.json
SH
```

Use `--check` instead of `--apply` if you want staged checks without installation.
`--apply` already performs those same checks, so running both is optional.

The smoke sample contains source frames 1, 37 and 73 at times 0, 1.5 and 3.0 s.
It should produce 18 PNGs and check 1,728 projected joint coordinates. Its
inspection cameras are fitted over the complete 96-frame source, so the full
render will use the same calibration. Each camera sees exactly the same state
at each timestamp.

Look at `renders/releve_smoke/front_0037.png` and
`renders/releve_smoke/shoe_dancer_002_0037.png`, together with the first/last
sample when useful. Return the terminal output and those images. The relevant
completion marker is `RELEVE_SMOKE_VERIFIED`. This does not earn a full temporal
render or playback pass.

The generator overwrites only its two named derived JSON files after validation.
The renderer refuses occupied output names by default. For an intentional rerun,
add `--overwrite` to the Blender script arguments. That replaces only that named
run's generated frame paths, invalidates its previous observations/report first,
and commits new observations only after all selected views succeed. Unlisted
files are left alone. A failed overwrite can leave mixed image files, but no new
completed observation record; consumers check the exact recorded file hashes.
You may instead choose a fresh `--output-name` and pass the corresponding
observation filename to the verifier.

## 2. Full render after inspecting the smoke sample

Once the smoke result is acceptable, run:

```bash
bash -e <<'SH'
cd ~/Projects/DanceMotion
if ! blender -b -t 2 --python-exit-code 1 \
  --python src/render_scene.py -- data/releve_sequence.json \
  --output-name releve_sequence > data/releve_sequence.log 2>&1
then
  cat data/releve_sequence.log
  exit 1
fi
python3 src/verify_releve_sequence.py data/releve_sequence_observations.json
python3 src/encode_releve_sequence.py --camera front
python3 src/encode_releve_sequence.py --camera shoe_dancer_002
SH
```

The complete run should produce 576 images and verify 55,296 projections.
Videos will be `renders/releve_sequence/front.mp4` and
`renders/releve_sequence/shoe_dancer_002.mp4`. Open both locally. Each must show
4 seconds with flat endpoints, staggered rises/falls, elevated heels and
stationary forefoot/toe material points. Report any popping, deformation,
sliding or framing problem even if numerical checks pass.

Video encoding uses the already installed FFmpeg and FFprobe. It rechecks the
observations and image hashes, streams the exact ordered PNGs, and verifies
decoded frame count, dimensions, frame rate and duration. Sparse smoke samples
are rejected by this ordinary consecutive-frame video path. Video re-encoding
requires `--overwrite` if the generated MP4 already exists. Human playback
remains a separate acceptance step.

## Outputs and evidence

| Output | Meaning |
| --- | --- |
| `data/releve_sequence.json` | Canonical scene states and procedural motion specification |
| `data/releve_sequence_math_report.json` | Full-source mathematical checks; no render/playback claim |
| `data/releve_smoke_observations.json` | Selected rendered frames, camera calibration, timestamps, image hashes, truth and recorded Blender geometry audits |
| `data/releve_smoke_report.json` | Independent checks for the selected 18 images |
| `data/releve_sequence_observations.json` | Complete rendered sequence with frame-aligned truth |
| `data/releve_sequence_report.json` | Full source/render consistency and image coverage report |
| `renders/releve_sequence/*.mp4` | Verified encoded streams; inspect locally for visual acceptance |

For each rendered frame, Blender checks every shoe vertex and topology, plus
the evaluated centers/radii/endpoints of the body primitives. The threshold
is 1e-6 m. Body capsules are still analytic approximations of the tessellated
rendered primitives; the audit does not certify equality of every body-surface
triangle to an analytic capsule.

The independent verifier recomputes FK/surfaces from the input state, checks
all annotations against the camera helper (0.001 pixel threshold), requires
complete selected frame/view/identity coverage, and verifies PNG headers,
dimensions and SHA-256 values. Whole bodies must fit the front/diagonal views;
all target shoes must fit their feet/inspection views with a 5% margin. Offscreen
upper-body joints in a shoe view are valid projections, not framing failures.
Projection and framing are not visibility labels. Equivalent tied minimum
vertices are accepted only when their region, location and clearance agree.

The three inspection cameras use simulator truth to choose their framing.
They are privileged diagnostics. The intent labels, identities, root states,
annotations and contact diagnostics remain supervisor-side truth, not inputs
to an as-yet-unbuilt RGB observer.

## Verification boundary at delivery

The uploaded Step 26 snapshot's 13 regression scripts passed here. New motion,
clock and verifier tests run without Blender; the verifier tests explicitly use
hand-built metadata and blank PNGs and do not establish rendering success.
The updater's check and install paths were executed on a fresh snapshot copy:
all 16 staged scripts passed, all nine payload files matched their source,
the original renderer backup matched byte-for-byte, and unrelated project files
were preserved. FFmpeg/FFprobe separately encoded a 96-frame blank-image fixture
at 24 fps for 4 seconds; the encoder also rejected a sparse inspection sample.
Python source compilation is not Blender execution. This environment has no
Blender executable, so actual evaluated-geometry audits, new rendered images,
static regeneration with the changed renderer and local playback remain to be
executed by David. The saved Step 26 evidence is preserved.

To intentionally regenerate the original static fixture later with the new
renderer, its already-occupied outputs require this explicit invocation:

```bash
blender -b -t 2 --python-exit-code 1 --python src/render_scene.py -- --overwrite
python3 tests/test_scene_projection.py
python3 tests/test_shoe_views.py
```

Do not run that regeneration merely to replace old evidence. The next earned
checkpoint is the smoke sample, then the complete video and its local playback.

Source basis: the supplied DanceMotion Step 26 project and handoff; numerical
values above were recomputed from that source and this generator. Evaluated
geometry access follows the official Blender 5.0 dependency-graph API:
https://docs.blender.org/api/5.0/bpy.types.Depsgraph.html .
