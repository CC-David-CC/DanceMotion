# Step 56: temporal observation delivery contract

## One reader, one observation representation

`dm56_shared.bind(project)` checks the original Step55 modules' paths and hashes
before importing them. `Catalog`, `SensorInput`, `Store`, the RGB input profile,
source-pointer format, and world-identity function are reused unchanged.
There is no source installer, alternate image reader, model, or tensor framework.
The `dm56_` entry points have distinct names from the earlier generic `workflow.py`.

The source adapter is intentionally bound to the accepted two-person Step52
sequence. It references 100 images, 25 exact original timestamps, four streams,
25 world samples, 1,600 3D joint labels and 6,400 projected labels. It does not
pretend the other 1,376 source instants have been rendered. The generic temporal
buffer does not depend on four cameras or their names.

The current source retains the exact ideal common clock as permitted sensor
metadata. A delivery tick in this profile has no delay: every delivered image
has timestamp exactly equal to the tick. Do not round timestamps or infer
clock offsets, exposure duration, shutter timing, or packet arrival times.

## Source observations versus delivered history

A source catalog lists what was rendered. A delivery schedule lists which of those
observations is actually supplied at each tick. Only supplied observations enter
a temporal history. Merely existing in the source catalog is not delivery.

`TemporalReader.advance(timestamp_s, observation_ids)` calls the unchanged
`Catalog.inputs()` to materialize original PNG bytes. It checks synchronous groups
and prevents switching world/appearance session within one reader instance.
`CausalHistory.advance(timestamp_s, received_sensor_inputs)` maintains only already
received inputs. Its input and output contain no world targets or actor labels.

The returned immutable `TemporalInput` contains:

- `timestamp_s`: the exact current clock tick;
- `new_observations`: tuple of actual current `SensorInput` records;
- `histories`: tuple of `StreamHistory` entries, one per stream previously seen.

Each history contains its opaque stream token, up to K received samples in
chronological order, and `newest_age_s`. K defaults to 8 in this experiment.
The newest age is computed from original timestamps, not frame counts. During a
gap the history may remain but its age increases. There is no hidden timeout,
interpolation, padding, black image, last-frame-repeat input, or prediction.
A total gap has `new_observations=()` even when historical samples remain.
Streams not yet received are not invented in the model packet.

Restoration keeps the same stream token. Previously withheld samples are not
backfilled. A failed event (including a corrupt image or future timestamp) does not
partially advance the clock or append some of its frames. Ticks must strictly
increase. Use a new reader to replay an alternative schedule or inspect an earlier
prefix; rewinding a live reader is rejected. The registry and duplicate-ID audit
are episode-scoped; the 8-sample cap bounds each image history, not corpus metadata.

## Separate supervision

`Catalog.supervised()` still resolves privileged world, camera and projected-label
references. The new two-person episode has a different world identity from the
prior ten-person episode, despite their shared underlying source performances.
They retain the same conservative lineage group. No train/test split is assigned.

For this sequence no first-surface pass has been performed. The existing view
reference slots therefore hold `surface_queries_ref: null`,
`surface_query_indices: []`, and explicit `surface_measurement_status:
"not_measured"`. Null means absence of a measurement source—not no obstruction.
It is not a reference to a fabricated empty query file. The existing Catalog
already accepts an empty index list; this additive adapter does not edit Step55's
measured records or weaken its source-specific verifier. Step56's source verifier
requires this exact absence state and rejects copied ten-person measurements.

This distinction reflects different available supervision, not a second sensor
input representation. The sensor input schema is identical in both steps.

There is no current supervised image group during the total gap. Offline truth
for that timestamp still exists and may be used separately by an evaluator; it
must not be emitted as visual evidence or called a prediction.

## Delivery experiments

The 25 retained samples are frames 701,705,...,797. Source timestamps span
approximately 7.00–7.96 seconds (0.96 s between first and last sample). The existing
25-fps presentation holds each still for an interval, giving 1 s of presentation.
The full physical recording is 14 s; this is not 14 s of RGB footage.

Fifteen fixed nonempty subsets of the four actual streams are tested through all
25 ticks. One additional schedule delivers 4, 2, 1, 0, then 4 views, for five ticks
per stage. It delivers 55 of the 100 original observations and withholds 45.
There are 16 schedules and 400 checked delivery ticks. These are selections of one
excerpt, not independent physical episodes. Exhaustive subsets are a bounded
four-camera regression, not a strategy for large variable-size sensor sets.

The membership schedule is a controlled observation-availability test, not a
network model. There is no latency, reordering, independent clock or asynchronous
fusion claim. Generic tests use one, three and seven constructed streams; the
native pixels still come from four fixed cameras.

## Usage

```python
# Launcher already added tools/observations_step56 to sys.path.
from pathlib import Path
from dm56_shared import bind
project = Path('/home/dflanag3/Projects/DanceMotion')
bind(project)
from dm55_io import Store, strict
from dm56_adapter import load_output
from dm56_temporal import TemporalReader
catalog = load_output(project)
store = Store(project, catalog.assets)
reader = TemporalReader(catalog, store, max_history=8)
# observation_ids are chosen by the external, declared availability schedule.
packet = reader.advance(exact_tick, observation_ids)
# Only packet goes toward a future model. No model is selected or executed here.
```

The executable `example_read.py --project . --tick 17` performs this on a real
all-camera gap and prints metadata, not PNG byte arrays. To inspect restoration,
use `--tick 20`. Both replay a prefix from a fresh reader.

## Outputs and verification

`data/observations_step56/` contains observations, supervision, artifact registry,
delivery schedules, delivery traces, plan and report. Index files reference numeric
truth and image bytes rather than rewriting them. `renders/observations_step56/`
contains the diagnostic page and script. `observations_step56_return.zip` includes
only these new files, with a manifest—not duplicated source images or full scenes.

The separate verifier checks every source-reference join and original image byte
hash, 375 synchronized groups and 1,600 input-order permutations, all 400 delivery
ticks against a separate received-prefix list calculation, and the runtime replay
through Catalog.inputs. It compares the generated review page with the indices.
It does not rerun source geometry or ray calculations.

The viewer contains privileged overlays and may preload images for smooth display;
it is not a model-input file or security sandbox. Its current pane only shows newly
delivered observations; history images are separately labeled with age and hidden
by default. Scrubbing reconstructs the causal prefix. Playback pauses at the end;
pressing Play there starts a fresh inspection, not a continuation across a loop.
Node checks compare all browser-side prefix calculations with Python traces.

## Failure and preservation

All old files remain byte-for-byte unchanged. Unknown source edits are refused,
not overwritten. Output directories and return archive are create-only. A failed
build preserves partial output and a failure report when its new directory exists.
There is no filesystem transaction, privileged-writer isolation, cryptographic
attestation, or concurrency lock. Use the unique setup log supplied in the guide.
Do not rerun the build to inspect completed outputs. Use
`dm56_verify.py --project . --check-only` or open the already produced page.
