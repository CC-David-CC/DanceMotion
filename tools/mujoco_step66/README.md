# DanceMotion Step66 — motion qualification pilot

Step65 is visually approved. The approval is recorded separately in
`evidence/step65_visual_approval.json`; the historical Step65 report remains
unchanged.

This experiment asks whether the accepted support-aware physical mannequin can
execute **two additional arm-coordination patterns** during its accepted
fixed-stance bend and torso motion. Each performance is simulated continuously
from the declared initial state. The original native integration, controller,
contact/fall observers, recording format, and measurement gates are reused.

## Run

Save the ZIP on the machine containing the existing project. If it is in Downloads:

```bash
cd /home/dflanag3/Projects/DanceMotion
python3 -B "$HOME/Downloads/DanceMotion-Step66-Motion-Qualification-Pilot.zip" --project "$PWD"
```

Replace the ZIP path if it was saved elsewhere. Run the ZIP directly; Python
verifies and extracts its exact contents into `tools/mujoco_step66`, then enters
the one runner. An existing byte-identical installation may be reused. A
different installation or existing experiment output causes a stop.

The native child uses the existing executable:

```text
tools/mujoco_step34/.venv/bin/python
```

It requires the accepted **MuJoCo 3.14.0** environment and NumPy already installed
there. BLAS thread counts are set to one for this child process, as in Step50.
There is no package installation, new environment, GPU requirement, or Blender
render in this pilot.

The experiment has **126,000 maximum integration steps**. Step50 recorded about
49 minutes for 204,000 steps on the earlier run. A simple work-ratio estimate is
about half an hour for this pilot; actual duration depends on the machine,
solver workload, and verification overhead. Native progress messages continue
through the run.

## Frozen trial plan

| Reference | 1 ms timestep | 0.5 ms timestep | Duration per trial |
|---|---|---|---:|
| Accepted whole-left regression | `regression_left_1000hz` | `regression_left_2000hz` | 14 seconds |
| Synchronous arms | `synchronous_arms_1000hz` | `synchronous_arms_2000hz` | 14 seconds |
| Cross-phase arms | `cross_phase_arms_1000hz` | `cross_phase_arms_2000hz` | 14 seconds |

The two regression trials execute first. Each must reproduce every original
dense integration-state witness within the existing reproduction tolerances,
match the original canonical-recording SHA256, and reproduce the complete
original motion verdict. Both must pass before a new candidate begins.

For synchronous arms, both elbows rise during 1–3 seconds, hold through
8 seconds, and return during 8–10 seconds. Both shoulders rise during
3–5 seconds, hold through 6 seconds, and return during 6–8 seconds.

For cross-phase arms, the original staggered elbow tracks remain intact while
the shoulder timing changes sides. Each shoulder retains its original axis and
signed amplitude. This is a change to a requested physical trajectory; no
accepted motion recording is mirrored or edited.

All six leg tracks and both torso tracks match the accepted whole-left plan by
value. Joint axes, signed amplitude sets, the 14-second horizon, original
settling/recovery windows, and maximum command-speed envelopes are preserved.

This boundary is deliberate. The current lower-body observer evaluates the
accepted bend's depth and measurement windows. Changing those targets would
require redesigning their measurement contract. The arm-composition pilot can
ask a new physical question while keeping every existing measurement meaningful.

## Inputs checked before new simulation

`checkpoint.json` records exact accepted dependency hashes. It covers the actual
low-level physics source closure, original model/profile/ground evidence,
current Step50 package, accepted Step50 report and target-geometry result,
approved Step65 report, and both original whole-left recordings.

The following **full original native traces** must still exist:

```text
data/mujoco_step50/whole_left_1000hz.jsonl.gz
data/mujoco_step50/whole_left_2000hz.jsonl.gz
```

Their complete canonical companions are also checked. The old return ZIP only
included review subsets of dense telemetry; those subsets cannot replace the
original integration traces. If an original is missing or changed, the run
stops before applying the source migration or creating new experiment output.
Return the exact stop message so the missing provenance can be resolved.

The accepted low-level loader is unchanged. This pilot does not require the old
full-study loaders to rerun every historical experiment. Native probes verify
actuator routing, free-root layout, relative orientation, contact-force mapping,
the existing captured optimizer regression, and the declared reference clock
before any trial integration.

## One shared episode executor

Step50 previously held its per-trial wiring inline. This package extracts that
existing wiring into `src/support_aware_episode.py`, then makes both Step50 and
Step66 call it. The same native runner, policy, observers, physical metrics, and
verdict composition serve the accepted regression and new references.

The guarded migration creates that one shared module and replaces exactly:

```text
tools/mujoco_step50/whole_study.py
tools/mujoco_step50/checkpoint.json
tools/mujoco_step50/SHA256SUMS.json
```

The current Step50 checkpoint gains the shared module's hash. Its current
package manifest gains the changed study/checkpoint hashes. Original source
bytes are backed up under a new timestamped directory:

```text
data/source_backups/step66-shared-episode-...
```

The migration receipt is `data/step66_episode_installation.json`. Historical
native reports, original reports' input hash maps, original package ZIPs,
recordings, and prior backup receipts are never rewritten. `migration.json`
and `evidence/whole_study.diff` make the source change reviewable.

Local edits or partial migrations cause a stop. An installation error triggers
best-effort rollback of only still-owned payload bytes; concurrent edits are
preserved. This is guarded per-file publication, not a multi-file filesystem
transaction or lock. Do not edit or run the project concurrently with the pilot.

## How outcomes are interpreted

Experiment completion and physical qualification are separate fields.

On a complete run, the runner prints:

```text
MOTION_QUALIFICATION_PILOT_EXECUTION_COMPLETE
```

The physical result will be one of:

```text
BOUNDED_ARM_COMPOSITION_PILOT_ESTABLISHED
ARM_COMPOSITION_PILOT_NOT_ESTABLISHED
```

Each new reference needs both integration-rate witnesses to pass all existing
motion requirements. These include tracking, signed holds, relative torso
orientation, lower-body measurements, uprightness, floor/self contact budgets,
support, sliding, saturation, return to rest, and the latched fall observation.
Two passing rates establish this bounded comparison; they do not estimate a
general numerical convergence rate.

A physically failed motion remains recorded. The declared controller continues
to the original horizon while numerical integrity permits. There is no retuning,
rerolling, pose correction, external support, or replacement of failed states.
A numerical-integrity failure stops the attempt and preserves partial evidence,
including the rejected optimizer problem when supplied by the existing solver.

All variants and rate pairs remain related to their accepted source family.
`lineage.json` leaves every record's `split_assignment` as `unassigned`. Frames,
cameras, actor copies, rate repeats, or this new report filename do not create
independent training/evaluation sources. Existing catalogs are not reassigned.
`approved_as_training_data` and `automatic_promotion` remain false.

## Return these results

After successful execution/publication, upload:

```text
/home/dflanag3/Projects/DanceMotion/data/mujoco_step66_return.zip
```

Also paste the final console lines. This ZIP contains the frozen plan, all six
trial evaluations, physical outcome, lineage, native probes, complete 100 Hz
canonical recordings, explicitly sampled 100 Hz diagnostic/controller rows,
source migration evidence, package source, and a SHA256 manifest. The archive is
read back and checked before its success marker is printed.

Every dense native integration, diagnostic and controller stream remains under
`data/mujoco_step66`. Review subsets retain original timestamps and integration
indices; their source hashes and full row counts are recorded. No claim about
every dense state or extremum can be inferred from the review subset alone.

If execution or publication fails after owning the output directory, the runner
attempts to write:

```text
/home/dflanag3/Projects/DanceMotion/data/mujoco_step66_failure_return.zip
```

It preserves finalized evaluations and available incomplete streams. If a stream
no longer matches its receipt, observed bytes are explicitly marked unverified
and the mismatch is recorded. An interrupted gzip may remain unreadable and is
still retained as partial evidence. If even failure packaging cannot complete,
the console names the retained evidence directory and packaging error.

Do not delete results or rerun to obtain a different outcome. There is no force,
automatic resume, or hidden retry path. The next step is to review this evidence,
then export and visually inspect any newly qualified physical recordings through
the existing scene/capture path.

## Validation shipped with the package

Evidence receipts distinguish pure target geometry, controlled execution tests,
filesystem/publication tests, and native work still pending on your machine.

- The unchanged low-level binder passed with genuine recovered inputs.
- All three desired references passed the existing geometry checks at 1,401
  timestamps each, covering 265 enabled capsule pairs per timestamp. The minimum
  sampled capsule gap was about 6.066 mm. The baseline target result matched
  Step50 exactly. This used the accepted expected-layout fixture and zero native
  steps; it is not a native trajectory result or continuous-time certificate.
- Differential tests compared the extraction with the exact original inline
  Step50 source across all ten historical trial shapes, including failures and
  stream closure, using controlled dependency responses.
- Pilot-contract tests cover frozen plans, complete rate-pair coverage,
  completed-but-failed motions, malformed receipts, original regression evidence,
  immutable source data and unassigned lineage.
- Installation, executable-ZIP, process-ownership and packet tests exercise
  actual filesystem/subprocess/archive boundaries with explicitly constructed
  fixtures. They do not manufacture native scientific evidence.

The native Step66 run has **not** been executed in the authoring environment.
The target geometry result alone cannot establish physical balance, tracking,
perception, general dance coverage, multi-person interactions, or real-camera
performance.

Optional extraction regression test, after ZIP installation:

```bash
tools/mujoco_step34/.venv/bin/python -B tools/mujoco_step66/tests/test_episode_extraction.py --project "$PWD"
```

The unit-test scripts print their results by default. Any optional result-file path must be
outside the package so verification cannot change contents recorded in its manifest.
