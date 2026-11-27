# DanceMotion Step 61 — sampled cross-person occlusion sequence

## Run on codiserver

Keep Step60 and all earlier accepted outputs. Save the ZIP in `~/Downloads/`, then:

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
test -f "$HOME/Downloads/DanceMotion-Step61-Occlusion-Sequence.zip"
test ! -L tools
mkdir tools/occlusion_step61
python3 -m zipfile -e "$HOME/Downloads/DanceMotion-Step61-Occlusion-Sequence.zip" tools/occlusion_step61
log="$(mktemp data/occlusion_step61_setup.XXXXXX.log)"
printf 'Log: %s\n' "$log"
bash tools/occlusion_step61/run.sh 2>&1 | tee "$log"
SH
```

Uses existing Python and Blender **5.0.1**. No dependency installation, source
replacement, physics, animation bake, body/lighting/material edit, or original
`.blend` save. All new output names must be unused. Do not remove partial outputs
or overwrite accepted images to defeat the occupied-output guard.

## Scope

| Item | Coverage |
|---|---:|
| Exact source frames | 701,705,...,797 |
| Saved timestamps | 25, original floating-point timestamps |
| Fixed camera images reused | 100 |
| Step60 occlusion images reused | 3: 701,749,797 |
| Missing occlusion images rendered | 22 |
| Complete observation catalog | 125 images, five streams, two dancers |
| Joint projection/first-surface records referenced | 8,000 |
| Surface exposure records referenced | 103,500 |
| Newly measured joint rays | 1,408 |
| Newly measured surface rays | 18,216 |
| Existing surface records reused | 85,284 |
| Presentation | 25 fps, one second |

The nominal interval is 7.00–7.96 seconds. The first-to-last sample span is 0.96 s;
25 displayed samples held one interval each make one second of presentation.
There is no new endpoint, retiming, interpolation, or fourteen-second RGB clip.

The exact accepted camera request at `data/occlusion_step60/camera_request.json`
is referenced by path and byte hash. `camera_occlusion_001` keeps one stream ID,
its 20 mm optics, and its existing hold → translate → hold path. The old
`camera_mobile_001` data stays intact but is not part of this five-stream catalog.

The 22 missing images form a sparse work batch, not a video by themselves. The
existing versioned `capture_work_request.v1` and unchanged capture scheduler
already express that workload. No capture source migration is necessary.

## Complete truth and camera evidence remain separate

Each ordinary observation still uses the unchanged Step55 `Catalog` and Step56
`TemporalReader`. Inputs remain original RGB bytes, dimensions, permitted exact
synchronized time, and opaque routing tokens. Camera calibration, identities,
complete poses, and obstruction evidence remain supervisor-only. The world
sample does not change when cameras are added, removed, or reordered.

Existing fixed-view measurements reference Step59 evidence. The accepted three
occlusion-view measurements reference Step60 evidence. Only the 22 missing
occlusion-view records are new files. No geometric labels are interpolated from
the three smoke captures. Each new record uses that image's native calibration
and the hash-bound evaluated mesh snapshot for its original timestamp.

The renderer's original-object/material fingerprints must match the retained
meshes. All 25 camera poses are checked against the accepted path. This is not a
second renderer, a MuJoCo proxy, or a hidden pose repair. The standalone verifier
recomputes new rays with the **same inherited intersector**, not an independent
algorithm. The native body geometry tolerance remains 1e-6 m, projection tolerance
0.002 px, and surface endpoint tolerance 1e-7 m.

## Witness histories, not assumed stories

The same four material IDs from Step60 remain locked. The accepted exposed →
other-dancer obstruction → exposed conditions at frames 701,749,797 must remain
true. Intermediate states are measured and preserved as returned: exposure,
self-obstruction, other-dancer obstruction, environment, outside camera domain,
or unresolved numerical boundary. The verifier does not force one monotonic
blockage interval and does not substitute a different point at each timestamp.

`witness_timeline.json` contains the measured state, blocker, named donor state,
and all five views' contributing observation IDs at each sample. Consecutive
identical states are summarized as *sampled runs*, not certified continuous
intervals. Adjacent changes retain both exact timestamps; `exact_transition_time_s`
is null. Other transitions may occur between observations.

Selected-view coverage is the existing `Supervisor.coverage()` union of persistent
material-point identities. A donor can supply evidence without changing the
blocked camera's label. Zero selected views contribute zero evidence. Complete
hidden targets stay available to the supervisor; no model infers them here.
Sparse surface samples are not dense pixel masks, visible-area percentages,
anatomical visibility, detected skeletons, or uniquely recovered metric pose.
The camera path was deliberately selected using truth: this is a curriculum
fixture, not evidence of held-out model generalization.

## Expected markers

```
STEP61_ACCEPTED_INPUTS_VERIFIED source_replacements=0
STEP61_CONTRACT_TESTS_PASS ...
STEP61_REUSE_READY fixed_images=100 occlusion_images=3 missing_images=22
CAPTURE_CAMERA_TRAJECTORY_NATIVE_VERIFIED samples=25
CAPTURE_RENDER 1/22 ...
...
SAMPLED_CAMERA_SMOKE_VERIFIED
STEP61_MEASURED_MISSING_VIEW ...
STEP61_NEAREST_HIT_RECHECK ...
CROSS_PERSON_OCCLUSION_SEQUENCE_VERIFIED
STEP61_RETURN_PACKAGE_CREATED ...
```

The inherited smoke marker verifies the sparse new batch. The final sequence
marker verifies the reference-composed full 25-sample result. Contract preflight
uses independent temporary copies (not hard links), actual accepted data and
explicitly constructed missing-view RGB/native fixtures. It prints per-sample
measurement progress. That is testing, not a substitute for Blender's native run.

## Inspection

After the completion marker:

```bash
xdg-open ~/Projects/DanceMotion/renders/occlusion_step61/index.html
```

Play/scrub at ½× or ¼×. **Occlusion view only** highlights the four material
witnesses across all 25 samples. **All views** adds complementary fixed evidence.
The current table names the measured donor states and selected contributors.
**No views** removes input panels and exposure support without changing the
complete supervisor target. Reverse display order changes no labels or coverage.

The witness-history cells are clickable and distinguish exposed, self-obstructed,
other-person-obstructed, unresolved, outside-domain, and environment states.
History displays all saved times as privileged diagnostic information; they are
not passed to a causal model. Original RGB, all sampled surfaces, joint first-hit,
and the explicitly privileged complete-pose overlay are also selectable.

A complete selected image set must decode before its labels and panels are
published. Rapid seeks discard obsolete display requests. A missing or corrupt
image stops display with the previous complete sample retained. The small display
cache is separate from model history. Playback stops at the end; restarting jumps
to the beginning and is not a seamless physical loop. Native wall-clock playback
quality remains the operator check.

## Files, returns and failures

```
data/occlusion_step61/         # work plan, 22 measurements, catalog, traces, report
renders/occlusion_step61/      # synchronized review page
data/capture_step61_missing/  # native sparse-batch annotations and verification
renders/capture_step61_missing/ # 22 new original PNGs
data/occlusion_step61_return.zip
```

Return the ZIP, uniquely named setup log, and playback/overlay observation. The
ZIP contains new evidence and 22 new images; prior files are hash-referenced.
Early failures get `data/occlusion_step61_preflight_failure.<unique-id>.json` and
do not reserve the measurement directory. Execution failures preserve partial
outputs and write `data/occlusion_step61/failure.json`. The shared capture may also
write `data/capture_step61_missing/failure.json`. The exact diagnostic path is
printed. An occupied destination is refused before dependent work; do not rerun
`run.sh` to view completed outputs.

Read-only verification (no new rendering; repeats new ray measurements):

```bash
python3 -B tools/occlusion_step61/dm61_verify.py --project . --check-only
```

## Execution boundary

The delivered validation record distinguishes actual executed software tests,
reused native evidence, and constructed test witnesses. The assistant workspace
has no Blender/bpy; it has not natively rendered the 22 new images. Your local run
must supply the native result. Browser tests of constructed frames do not certify
visual smoothness or simulated-world fidelity of new RGB.
