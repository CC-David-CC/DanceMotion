# Observation registry and reader contract

## Data roles

`observations.json` is the permitted metadata registry. Each row is an exposure
from a stream: an opaque ID, opaque stream ID, timestamp, width, height, and image
artifact handle. `Catalog` rejects additional row fields rather than silently
forwarding undeclared truth into future learning code.

`artifacts.json` is an infrastructure-only table. It binds artifact handles to
project-relative paths, kinds and SHA-256 values. `Store.read()` checks image bytes
before returning them. `SensorInput` does not expose these original filenames.
The accepted input profile is RGB8 PNG; the input boundary also checks its header
and dimensions. Full image validation is inherited through the unchanged hash.

`supervision.json` contains:

- episodes: authoritative scene reference and source lineage;
- world_samples: a reference to an original source frame and its derived 3D labels;
- views: a world sample, its camera-sample reference, projected-label reference,
  and indices into the original first-surface query array;
- sessions: alternate lighting appearances of the same episode;
- bindings: an observation's session and view truth;
- source_acceptance: the immutable Step 53 and Step 54 certificates.

Only references, membership and identity metadata are copied into supervision.
Original body positions, joint rotations, projections and intersected triangles
are not duplicated into a competing numerical truth representation.

References use `{asset_id, pointer}`. The pointer is a JSON pointer with `~0` and
`~1` escaping; array indices are explicit. File paths are normalized, project-relative
and cannot traverse symlinks. Hashes bind full bytes, not merely a selected snippet.

`selections.json` contains observation-ID lists, not duplicated observation rows.
A group ID is determined by its sorted membership. A camera-local history is
strictly ordered by the original retained timestamps.

## Usage in a future loader

```python
from pathlib import Path
from dm55_io import Store, strict
from dm55_verify import load_catalog

project = Path('/home/dflanag3/Projects/DanceMotion')
catalog = load_catalog(project)
store = Store(project, catalog.assets)
selections = strict((project / 'data/observations_step55/selections.json').read_bytes())

group = selections['groups'][0]
catalog.group_target(group)  # supervisor-side integrity check only
inputs = catalog.inputs(store, group['observation_ids'])
# Model-side: decode input.png_bytes; use declared timestamps; retain per-stream
# state using routing tokens. Do NOT embed routing tokens as predictive features.
# No model or tensor library is selected or required in Step55.

# Separately, in the supervisor/evaluator:
reference = catalog.supervised(group['observation_ids'][0])
world = store.resolve(reference['world_sample']['source_state_ref'])
camera = store.resolve(reference['view']['camera_sample_ref'])
```

The imports above are from `tools/observations_step55`. The shipped
`example_read.py` performs the corresponding path setup by being in that folder.
Verify output integrity with `dm55_verify.py --check-only` before consuming an
externally modified catalog. `load_catalog()` validates structure; the separate
verifier establishes its source correspondence.

## Present sampling scope

All selected images are known co-observations of one scene at an exact ideal
common timestamp and under one lighting condition. The selection relationship
is provided by the supervisor, not estimated from pixels. This is appropriate
for an initial controlled training interface, but is not the eventual unknown
multi-room association service.

A group deliberately excludes a second observation from the same stream. Multiple
times from one stream belong to `history(stream_id)` instead. Empty input lists
represent missing evidence, while empty supervised groups are rejected.

Per-observation camera references can point to different camera states in a future
supported source. In the real regression data they resolve to constant calibration.
Constructed changing-reference tests are schema checks, not moving-camera results.

## No hidden data multiplication

The 135 subsets use exactly 36 images, three world-state samples and twelve
camera/time geometric label sets. Three lighting appearances are alternate
sessions, not twelve physical cameras. Ten scene identities reuse two original
simulated performances. All derivatives share the same unassigned lineage group.

A future experiment may expose exact calibration as an explicit oracle profile.
That must be a separate, versioned input contract rather than silently adding
camera poses to the current image-only record.

## Failure and integrity semantics

Creation uses exclusive files and fresh directories, with before/after checks of
original source hashes. This is not a multi-directory transaction, cryptographic
signature system, or protection against a hostile concurrent writer. Failures
retain partial outputs and a diagnostic JSON. No old files are rewritten and no
automatic fallback, frame fabrication, source repair or tolerance relaxation exists.
