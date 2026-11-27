# DanceMotion — Step 63: single-dancer motion atlas

**Run this on `codiserver`, inside the existing `/home/dflanag3/Projects/DanceMotion` project.**

This package selects six original poses from each of the accepted left/right
14-second recordings and captures each performance alone through the four fixed
cameras. It produces **48 native RGB images**, **384 timestamped 3D joint
targets**, and **1,536 joint projections** if all native checks pass.

Step 62 is closed by the review included under `evidence/step62/`. Its visual
approval is already complete. This package advances to a new experiment.

## Run

Download `DanceMotion-Step63-Motion-Atlas.zip` to `~/Downloads`, then:

```bash
cd /home/dflanag3/Projects/DanceMotion

python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile

archive = Path.home() / "Downloads" / "DanceMotion-Step63-Motion-Atlas.zip"
destination = Path("tools/pose_step63")
if destination.exists():
    raise SystemExit("tools/pose_step63 already exists; preserve it and report that result.")
with ZipFile(archive) as bundle:
    for member in bundle.infolist():
        path = Path(member.filename)
        if path.is_absolute() or ".." in path.parts or (member.external_attr >> 16) & 0o170000 == 0o120000:
            raise SystemExit("Unsafe archive member: " + member.filename)
    destination.mkdir(parents=True)
    bundle.extractall(destination)
print("Installed:", destination.resolve())
PY

python3 -B tools/pose_step63/run.py --project .
```

Use the existing Python and Blender 5.0.1 environment. The runner uses the `blender`
executable on `PATH`. It installs no packages, downloads no weights, and makes no
changes on the training hosts. Its normal native commands print live progress and
write logs. Scene creation checks all 1,401 original samples per case, so allow the
two inspection passes and 48 image renders to finish.

The final success markers are:

```text
SINGLE_DANCER_POSE_ATLAS_VERIFIED
STEP63_RETURN_PACKAGE_CREATED .../data/pose_step63_return.zip
STEP63_REVIEW .../renders/pose_step63/index.html
```

## Inspect and return

Open the new atlas:

```bash
python3 - <<'PY'
from pathlib import Path
import webbrowser
page = Path("renders/pose_step63/index.html").resolve()
if not page.is_file():
    raise SystemExit("The Step63 atlas has not completed.")
print(page)
webbrowser.open(page.as_uri())
PY
```

The page shows each original timestamp as four camera views. It also links to the
existing capture viewer for geometric overlays. Inspect whether the selected
limb arrangements differ meaningfully, whether the one visible dancer and overlay
agree, and whether the four viewpoints provide useful views of the body.

Return **`data/pose_step63_return.zip`**, together with a brief observation about
the new atlas. A numerical completion marker establishes the declared native
checks; new visual approval remains your observation.

If the runner stops, return **`data/pose_step63_failure_return.zip`** and the last
terminal lines. The package preserves partial outputs and does not automatically
retry or weaken a check. If it cannot create that ZIP, it prints the evidence
directory. Repeating the same run refuses to overwrite the existing experiment.

## What this experiment changes

The accepted two-person instance descriptor supplies one singleton request for
`dancer_001` and one for `dancer_002`. Each retains its existing constant XY
placement, all original root positions and rotations, source recording, and exact
stored clock. The stage, lighting, fixed cameras, and capture settings remain the
accepted ones. Full fixed-camera framing requirements remain active.

The shared recorded-instance compiler creates two new source files. The existing
native inspector exports and verifies two new `.blend` files, each containing the
full 1,401-sample performance. The current capture pipeline opens those new files
and renders only the selected original samples. It does not rebuild the animation
during capture. Prior source code, scenes, recordings, and captures are preserved.
This package contains an orchestrator; it installs no replacement renderer,
kinematics, body model, or capture implementation.

New outputs are under:

| Purpose | Location |
| --- | --- |
| Plan, coverage, reports, commands and logs | `data/pose_step63/` |
| New left source and readback reports | `data/physics_step63_left*.json` |
| New right source and readback reports | `data/physics_step63_right*.json` |
| New native scenes | `scenes/physics_step63_left_inspection.blend`, `scenes/physics_step63_right_inspection.blend` |
| Left annotations and raw images | `data/capture_step63_left_atlas/`, `renders/capture_step63_left_atlas/` |
| Right annotations and raw images | `data/capture_step63_right_atlas/`, `renders/capture_step63_right_atlas/` |
| Combined visual atlas | `renders/pose_step63/index.html` |

The return ZIP includes source/annotation records, image bytes, review pages,
logs, package source, and SHA-256 bindings. Native `.blend` files remain on your
machine; their readback reports and hashes are returned.

## How poses are chosen

The selection metric subtracts the pelvis position from all 32 joint positions.
This removes translation **only for comparison**; nothing recenters the rendered
dancer. World orientation is retained. The distance between two samples is the
root-mean-square Euclidean distance across the 32 corresponding joints, in meters.

Starting with the earliest original sample, deterministic farthest-point selection
adds the sample most different from its closest existing representative. Exact
ties choose the earliest source frame. Selection stops at six original timestamps
and displays those timestamps chronologically. No new intermediate state is made.

Local computation over your real recordings selected the following for both cases:

| Original frame | Approximate source time |
| ---: | ---: |
| 1 | 0.00 s |
| 402 | 4.01 s |
| 551 | 5.50 s |
| 649 | 6.48 s |
| 743 | 7.42 s |
| 877 | 8.76 s |

The runner recomputes selection from the hash-bound recordings. Exact floating-point
timestamps are retained in the plan. It reports coverage of all 1,401 samples per
performance, per-joint movement ranges, and the distance from every sample to its
nearest selected representative. No minimum diversity threshold declares the
movement repertoire sufficient.

The measured worst nearest-representative RMS distance is approximately **0.0551 m**
for each performance. This describes a sparse summary of these recordings; it is
**not a pose-estimation accuracy result**. The largest individual-joint residual
is about **0.1499 m**, which also makes the six-image-per-view sampling limit explicit.

## Evidence boundary

This step creates new views of **two existing performances in one parent experiment**.
It creates no new physical movement, choreography, population interactions, learned
model, or independent train/test episodes. Sparse selected timestamps are a still
atlas, not a continuous video. Projection labels do not establish measured
anatomical visibility; this step does not add surface-exposure measurements.

Full simulator targets are retained as supervision. They are not inserted into a
learner's image inputs. The later three-person, ten-person, model-training, and
real-camera decisions are described in `NEXT_EXPERIMENTS.md`.

## Checks completed before delivery

See `validation/validation.json` for executed checks and their exact scope.
The selection and file/workflow tests are included. The existing pure-Python
recorded-instance importer was run on both actual 1,401-sample recordings and the
selection was computed from the recovered, hash-matched source definitions.
Native Blender rendering is pending your local run; no generated native images or
successful native Step63 result are claimed in this download.

The included Step62 audits are historical review tools, not prerequisites to this
run. Their optional NumPy/Pillow/Node dependencies are not dependencies of Step63.
