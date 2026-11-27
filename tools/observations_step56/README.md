# DanceMotion Step 56 — Temporal observations

## Run on codiserver

Keep Steps 52–55 unchanged. Save `DanceMotion-Step56-Temporal-Observations.zip`
in `~/Downloads/`, then run:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test -f "$HOME/Downloads/DanceMotion-Step56-Temporal-Observations.zip"
test ! -L tools
mkdir tools/observations_step56

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step56-Temporal-Observations.zip" \
  tools/observations_step56

log="$(mktemp data/observations_step56_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"

bash tools/observations_step56/run.sh 2>&1 | tee "$log"
SH
```

This is standard-library Python. It does not install dependencies, start a server,
call Blender, render images, step physics, run ray queries, or train a model.
There are no source replacements. The new tool and output names must be unused.
The original Step55 reader and all prior checkpoints remain unchanged.

## Scope

Reuse the accepted Step52 two-dancer sequence: frames 701,705,...,797, four fixed
cameras, 25 timestamps and 100 original 1280×720 RGB PNGs. The physical recording
contains 14 seconds, but this rendered excerpt spans nominal 7.00–7.96 seconds.
It has 1 second of presentation at 25 fps, not 14 seconds of RGB footage. Exact
source timestamps are retained rather than replaced by presentation time.

The index references 25 authoritative two-person world samples, 100 camera/time
label sets, 1,600 3D joints and 6,400 projected joints. No geometry is recomputed.
The two-person world identity is different from the ten-person scene. Their
underlying performance lineage still overlaps, so changing scenes must not create
an artificial train/test split. No dataset split is assigned by this step.

First-surface supervision for this sequence is explicitly **not measured**. The
view records have a null query-source reference and an empty index list, not a
false visibility/unobstructed label or a copy of ten-person Step54 results.

## What is new

An observation catalog says which images exist. A delivery schedule says which
images are actually supplied now. A causal history contains only those already
supplied, with their original timestamps. These are different domain concepts;
there is still one source of images and one shared `Catalog.inputs()` reader.

The model-side packet contains an exact clock tick, newly delivered image records,
and per-stream histories. The immutable image records retain only PNG bytes,
dimensions, exact synchronized timestamp, and opaque routing tokens. No world
state, calibration, dancer ID, source filename, projected joint or obstruction
label enters the packet. Routing tokens are not model features.

Each history keeps the last **eight received samples** for that stream. A gap
increases the age of its latest sample; it does not silently refresh its timestamp.
Restoration keeps the same stream token and prior received history, subject to the
eight-sample cap. Withheld frames never enter the history retroactively.

The same generic buffer handles arbitrary stream tokens and counts. The actual
fixture is still four stationary, ideally synchronized cameras in one room.

## Delivery schedules

All fifteen nonempty fixed subsets of the four cameras are exercised throughout
all 25 timestamps. The sixteenth schedule is:

| Selected source frames | Approximate source times | Current views |
|---|---|---:|
| 701–717, stride 4 | 7.00–7.16 s | 4 |
| 721–737, stride 4 | 7.20–7.36 s | 2 |
| 741–757, stride 4 | 7.40–7.56 s | 1 |
| 761–777, stride 4 | 7.60–7.76 s | 0 |
| 781–797, stride 4 | 7.80–7.96 s | 4, restored |

The schedule delivers 55 original images and withholds 45. It is not network-loss
simulation, independently clocked capture, an asynchronous queue, or learned
fusion. There are 400 checked ticks across the sixteen schedules, reusing the same
100 unique images. These are not 400 independent motion samples or new episodes.

When no views are delivered, `new_observations` is empty. Prior history can remain
with nonzero age. No black image, duplicated current frame, interpolation, or
prediction is substituted. Offline truth still exists for that time, but is not
a current image group or evidence supplied to a model.

## Expected completion

```text
STEP56_ACCEPTED_INPUTS_VERIFIED images=100 prior_artifacts=208 source_replacements=0
STEP56_CONTRACT_TESTS_PASS tests=72
STEP56_DELIVERY_CHECK 1/16 ...
...
STEP56_TEMPORAL_INDEX_WRITTEN observations=100 world_samples=25 delivery_scenarios=16
TEMPORAL_OBSERVATIONS_VERIFIED
Observations: 100 | Streams: 4 | World samples: 25 | Delivery scenarios: 16
Ticks: 400 | Membership delivered: 55 | Withheld: 45 | Zero-current ticks: 5
STEP56_RETURN_PACKAGE_CREATED .../data/observations_step56_return.zip
```

The source binding checks all 208 old artifacts and shared-runtime files by their
uploaded hashes. It inherits the prior native qualification; it does not repeat
geometry, rendering or ray validation. If a source hash differs, preserve the edit
and log rather than replacing the file to force acceptance.

## Inspect the page

```bash
xdg-open ~/Projects/DanceMotion/renders/observations_step56/index.html
```

The default schedule is **4 → 2 → 1 → 0 → restored 4**. Use Play, the slider, or
Previous/Next to move through the 25 samples. Quarter speed makes the short gap
and restoration easier to inspect.

The current-observation area shows only newly supplied images. At the zero-view
stage it has no image panels. The separately labeled history section retains
received timestamps and displays the age of the latest sample for each seen
stream. Optional history thumbnails are explicitly historical and are off by
default. They are never supplied as current images.

Enable privileged skeleton overlays to check image-label alignment. They show the
original projected truth, not visibility or detections. The page's supervisor
section also makes explicit that an offline world target during a gap is not an
observation. This diagnostic page may preload images and contains privileged
labels; do not use the page itself as serialized model input.

Change to a fixed one-, two-, three- or four-view schedule and reverse display
order. Identities and chronological histories should not change under reordering.
Switching schedules restarts the inspection. Scrubbing backward rebuilds the
selected received prefix rather than retaining future history. The live Python
reader rejects clock reversal; it must not be rewound in a future online model.

Playback pauses at the end. Pressing Play at the endpoint starts a fresh
inspection; it is not evidence of a continuous looping trajectory.

## Files produced

```text
data/observations_step56/
    plan.json
    observations.json
    supervision.json
    artifacts.json
    delivery_schedules.json
    delivery_trace.json
    report.json
renders/observations_step56/
    index.html
    review.js
data/observations_step56_return.zip
```

The return ZIP contains only new indices, delivery traces, hashes and diagnostic
files. It does not duplicate the original images, full scenes, or ray evidence.
Those remain referenced from their accepted locations.

## Read-only inspection commands

After a successful build, verify without rewriting outputs:

```bash
cd ~/Projects/DanceMotion
python3 -B tools/observations_step56/dm56_verify.py --project . --check-only
```

Inspect the real image-only input at a total-gap tick and at restoration:

```bash
python3 -B tools/observations_step56/example_read.py --project . --tick 17
python3 -B tools/observations_step56/example_read.py --project . --tick 20
```

These materialize the original PNGs through the shared reader but print only
metadata. No learning framework is used. The package's CONTRACT.md documents
`TemporalReader`, `CausalHistory`, and the model/supervision boundary.

## On failure

Leave partial results and earlier checkpoints intact. The workflow is create-only
and refuses an occupied destination. It is not a filesystem transaction or a lock
against a concurrent privileged writer. Failure details are written to
`data/observations_step56/failure.json` when the new directory exists; an earlier
preflight stop is recorded in the unique setup log.

Return `data/observations_step56_return.zip`, the uniquely named setup log, and
any unexpected viewer behavior. On a stop return the log and failure.json when
present. Do not rerender or rebuild the prior sequence.
