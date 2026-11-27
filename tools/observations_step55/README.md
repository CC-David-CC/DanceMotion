# DanceMotion Step 55 — camera-independent observation index

## Run on codiserver

Keep the accepted Step 52–54 outputs intact. Save
`DanceMotion-Step55-Observation-Index.zip` in `~/Downloads/`, then run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step55-Observation-Index.zip"
test ! -L tools
mkdir tools/observations_step55

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step55-Observation-Index.zip" \
  tools/observations_step55

log="$(mktemp data/observations_step55_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"

bash tools/observations_step55/run.sh 2>&1 | tee "$log"
SH
```

There is **no installer or source replacement**. This is standard-library Python
only. No Blender execution, physics, ray casting, RGB rendering, model download,
GPU allocation, dependency installation, or training occurs. The new tool and
output paths must be unused. Existing outputs are never overwritten.

The input binding is deliberately to the completed Step 54 evidence you returned.
It checks 75 original artifacts by their full byte hashes. This inherits their
prior geometric/native qualification; it does not rerun that qualification or
require opening the original `.blend`.

## What this step does

Build one observation registry over the **36 existing images**. Each image can be
selected individually, within its own sparse stream history, or in a set with
other views of the same recorded scene sample and lighting appearance.

| Item | Coverage |
|---|---:|
| Original images referenced, not copied | 36 |
| Physical camera definitions in the source fixture | 4 |
| Alternate appearance sessions | 3 |
| Logical stream histories (four cameras × three sessions) | 12 |
| Retained timestamps per history | 3 |
| Authoritative world samples | 3 |
| Shared geometric camera/time label sets | 12 |
| Referenced geometric first-surface queries | 3,840 |
| Nonempty camera subsets exercised | 135 |
| Input-order checks across these groups | 576 |

The exact source times are retained, not rounded to nominal 4.0, 7.5 and 11.0 s.
These histories are **three sparse still observations**, not three-frame video
at a fabricated frame rate. This does not index the full fourteen-second RGB
sequence, since only the accepted three ten-person samples are present here.

There are 15 nonempty subsets of the current four cameras. Across three times
and three lighting sessions that gives 135 selections: **36 singletons, 54 pairs,
36 triples and nine four-view sets**. These are alternate input selections, not
135 independent physical performances or new rendered examples.

The generic catalog and selector have no NE/NW/SW/SE slots and no four-camera
shape. Constructed tests also exercise one, three and seven arbitrarily named
streams. The adapter remains bound to the actual accepted four-camera source;
this is not native evidence for seven cameras or moving views.

## Image inputs and privileged supervision are separate

`Catalog.inputs()` returns immutable `SensorInput` records containing only:

- original RGB PNG bytes;
- the retained ideal synchronized timestamp and image dimensions;
- opaque observation and stream routing tokens.

There is **no camera pose, intrinsics, room identity, dancer count or identity,
joint coordinate, projected skeleton, source filename, or obstruction label** in
that record. The routing tokens are bookkeeping for the loader and temporal
state, **not categorical features to feed to a model**.

The exact common clock is an explicitly permitted input of this first fixture.
It does not establish synchronization of future phone clocks. No exposure
interval, rolling-shutter duration, packet-arrival time or calibration estimate
is invented from missing metadata.

`Catalog.supervised()` is a separate supervisor-only call. It returns references
to the original world state, camera sample, projections and Step 54 first-surface
evidence. A `Store` resolves those references through a hashed artifact registry.
All numeric labels remain in their original authoritative files; the index does
not calculate new poses or surfaces and does not replace the canonical decoder.

This separation is a **Python API/data-role contract**, not filesystem isolation.
Training code must keep the artifact resolver, supervision metadata and diagnostic
page outside the model-input path. The page intentionally displays privileged
information for human inspection; it is not a serialized training input.

## World identity does not depend on the selected cameras

An episode fingerprint binds the room geometry, original motion provenance,
sample clock and every recorded world state. It excludes capture-rig definitions,
lighting and inspector settings. The full source artifact still retains its own
byte hash for integrity checks.

A per-observation reference supplies its camera sample. All samples in this real
fixture happen to refer to the same calibration per camera. The data model does
not require that to remain constant for other supported capture sources.

Choosing fewer cameras keeps the same authoritative world target. Camera-list
order changes neither a group's identity nor its target. The actual targets may
include hidden information: exact supervision is not a promise that every
single-view input uniquely determines the complete world.

## Grouping rules

The implemented sampling contract is **synchronized co-observation from one
appearance session**. The sampler knows this relationship from source metadata;
it is not a learned association result.

A group contains one or more real observations, without padding or duplication.
Unknown IDs, duplicate observations, two frames from one stream, mixed times,
and mixed appearance sessions are rejected. Lighting variants of one camera
are not passed off as additional physical cameras. Unrelated worlds are not
forced into a shared target.

The package also records a **4 → 2 → 1** selection demonstration across the three
retained timestamps. It selects existing observations; it does not simulate
network loss, alter clocks, or run a recurrent model. An empty `inputs([])` result
means no observation. It does not fabricate a black frame or predict a new state;
an empty set cannot be published as a supervised synchronous image group.

Exhaustive subset enumeration is budgeted and used only for this small regression
fixture. A future large camera collection should use explicit sampled subsets,
not materialize its full exponential powerset.

## Source lineage is preserved

All lighting, camera and subset variants remain in one conservative leakage
group. Both the exact source recording hashes and the shared physical-experiment
hash participate. This prevents merely changing an angle, illumination or source
trial within that experiment from silently producing a held-out performance.

No train/validation/test assignment is made. The current ten scene instances
still reuse **two physical performances**. A split-validation helper rejects
conflicting assignments for overlapping lineage tokens, but this package is not
a corpus partitioner or a training launch.

## Outputs

New outputs only:

```text
data/observations_step55/
    plan.json
    observations.json    # permitted sensor records and opaque image references
    supervision.json     # source references, camera samples, lineage and bindings
    artifacts.json       # original project-relative paths and SHA-256 values
    selections.json      # 135 reference-only selections and 12 sparse histories
    report.json
renders/observations_step55/
    index.html
    review.js
data/observations_step55_return.zip
```

The return ZIP includes only new indices, hashes and diagnostic files. It does not
copy the 36 PNGs, the full scene or the evaluated meshes. Resolving it elsewhere
requires the unchanged earlier sources; those were already supplied in the
Step 54 return archive.

## Completion and inspection

Expected markers:

```text
STEP55_ACCEPTED_INPUTS_VERIFIED images=36 prior_artifacts=75 source_replacements=0
STEP55_CONTRACT_TESTS_PASS ...
STEP55_OBSERVATION_INDEX_WRITTEN observations=36 groups=135
OBSERVATION_INDEX_VERIFIED
Observations: 36 | Streams: 12 | Synchronous subsets: 135
World samples: 3 | View truth sets: 12 | First-surface references: 3840
STEP55_RETURN_PACKAGE_CREATED ...
```

Then open the existing-image inspection page:

```bash
xdg-open ~/Projects/DanceMotion/renders/observations_step55/index.html
```

Select one, two, three or four cameras, change the retained timestamp or appearance,
and reverse display order. The selected inputs are shown below the images, with
the binary payload omitted from that text preview. Supervision overlays are off
by default and explicitly labeled privileged. Turning them on reveals the
unchanged skeletons, IDs, obstruction counts and world-target handle.

The "No current views" button demonstrates an empty input set, not inference
through a gap. This page has no playback clock because these are sparse stills.

## Inspectable API example

`example_read.py` reads one catalog group through the image-only interface and
prints routing/timing/dimension information, not the actual PNG byte array:

```bash
python3 -B tools/observations_step55/example_read.py \
  --project . --group-index 0
```

The reusable calls are illustrated in `CONTRACT.md`. A separate read-only check
of already completed outputs is available through:

```bash
python3 -B tools/observations_step55/dm55_verify.py --project . --check-only
```

Do not rerun the build to inspect completed outputs. It intentionally stops if
its destination is occupied. Preserve partial files and the unique setup log on
failure; do not delete evidence just to bypass that guard.

## Evidence boundary

The package tests actual accepted Step 54 file content and constructed selection
edge cases. The separate verifier reopens the published index and checks every
source join, all 36 image inputs and every subgroup/permutation. It does not
recompute kinematics, rasterization, nearest-ray intersections or native geometry.

The complete Python workflow can run in this development workspace because it
needs neither Blender nor MuJoCo. Delivery validation distinguishes that execution
on your uploaded evidence copy from execution on codiserver. Headless browser validation uses the unchanged viewer code and original PNG bytes
in an in-memory harness. This workspace blocks file and localhost navigation;
ordinary local-file opening is therefore left to your existing browser workflow.
No renderer is involved in the viewer checks.

No model has been trained. No moving-camera capture, pose estimation,
asynchronous alignment, multi-room inference, unrestricted camera count, or
sim-to-real result is claimed. First-surface ownership remains geometric evidence,
not anatomical visibility or image observability.

Return `data/observations_step55_return.zip`, the unique setup log, and any
inspection-page problem. No old capture, physics or ray-query step needs rerunning.
