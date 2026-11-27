# DanceMotion Step 37B — self-contact response study

## Evidence motivating this study

The operator's Step 37 experiment completed, but returned
`SELF_CONTACT_NOT_QUALIFIED`. The original no-self-contact trial reached a
minimum signed gap of -121.230871 mm. Enabling the structural collision policy
reduced the worst gap to -6.561717 mm at 1,000 Hz and -6.866631 mm at 2,000 Hz.
The residual worst pair is a palm pad against the thigh on the same side,
around 0.411–0.412 seconds. Native distances, contact distances, and independent
capsule checks all exceeded the predeclared 5 mm budget. All three powered
holding trials remained successful.

This is an experimental outcome, not an installer failure. Do not relabel the
Step 37 report, raise its budget, delete collision pairs, repair output poses,
or repeat the old run expecting a different result.

## Question and boundaries

Does a faster *normal* contact response reduce the residual impact overlap while
preserving the same mechanical model, controller, friction response, and standing
behavior? The reports motivate this hypothesis; they do not establish its answer.

Three fixed recipes are tested, not an adaptive parameter search:

| Recipe | Normal `solref` | Tangential `solreffriction` |
|---|---|---|
| `tau10ms` | `0.01 1` | `0.01 1` |
| `tau5ms` | `0.005 1` | `0.01 1` |
| `tau2p5ms` | `0.0025 1` | `0.01 1` |

The original model leaves `solreffriction` unspecified. Its effective default
inherits `solref`, hence the explicit `0.01 1` preserves the original tangential
law in all three candidates. The `tau10ms` run is an equivalence/reproduction
control, not a claimed improvement. All 609 self-contact pairs receive the same
normal parameter. The 57 structural exclusions are unchanged.

This is a change to modeled contact compliance, NOT merely increased solver
accuracy and NOT measured human tissue behavior. It can change impact forces and
trajectories; those consequences are recorded. No candidate is installed or
promoted automatically.

The floor contact law, contact impedance, friction coefficients, zero margins,
geometry, inertias, joint limits, gains, torque limits, integrator, solver and
behavioral thresholds are unchanged. Every recipe is compiled and checked
against the reference. The time constant is above twice each trial timestep;
MuJoCo's reference-safety mechanism remains enabled.

## Architecture

No installer or source edits. This package imports the existing shared
`tools/mujoco_step36/experiment.py` integration runner, controller, and contact
observer. It reuses Step 37's structural policy, independent canonical capsule
audits, and unchanged qualification function. It contains no second integration
loop, controller implementation, state-correction path, or automatic model swap.

Model candidates are derived from the exact recorded Step 37 XML. A full XML
comparison permits only the declared normal-response change and explicit
preservation of the original friction response. The installed implementation
hashes must match the Step 37 report. The earlier receipt chain is checked too.
The source JSON and native Blender files are not edited or opened for writing.

The old no-self-contact negative control is referenced from Step 37; it is not
rerun and is not counted as newly executed steps. The original 10 ms response is
rerun through all five cases. Gap reproduction must be within 0.05 mm and final
center of mass within 0.1 mm, with the same hold outcomes. These are distinct
numerical reproduction comparisons, not substitutes for the unchanged 5 mm
self-contact acceptance budget. A reproduction discrepancy stops the study.

## Run on codiserver

Save `DanceMotion-Step37B-Contact-Response.zip` in `~/Downloads/`.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test ! -L tools
mkdir tools/mujoco_step37b

python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step37B-Contact-Response.zip" \
  tools/mujoco_step37b

bash tools/mujoco_step37b/run.sh \
  2>&1 | tee data/mujoco_step37b_setup.log
SH
```

Reuse the existing Step 34 `.venv`. No downloads, dependency installation, sudo,
Blender export, training, or change to earlier project sources. Tests create
short-lived fixtures in the system temporary directory. Study evidence is
written only to fresh project `data/` directories. Do not edit files concurrently.

There are five original trials per recipe: passive 1,000 Hz and 2,000 Hz for
0.68 seconds; nominal powered holds at both rates for four seconds; and the
four-second 2-degree tilted-start hold at 1,000 Hz. Thus there are 15 trials,
with at most 54,120 integration steps. An early powered fall is a retained
outcome. A native engine warning, nonfinite state, unauthorized force, changed
input, or numerical integrity failure stops the study and preserves evidence.

The command prints each recipe/trial and ordinary `STEP36_PROGRESS` messages
because it deliberately calls the existing integration runner. Passive trials
are shorter than its one-second simulated-time progress cadence.

Success of the execution ends with:

```text
CONTACT_RESPONSE_STUDY_COMPLETE
Bounded passes: [...] (no model automatically adopted)
Report: .../data/mujoco_step37b/report.json
```

An empty bounded-pass list is a valid *completed but unsuccessful* study. Do not
change thresholds, omit failed trials, or describe completion as qualification.
The `tau10ms` control is expected to retain the current failure.

## Outputs

- `data/mujoco_step37b/plan.json` — fixed plan written before trials.
- `data/mujoco_step37b/baseline_reproduction.json` — old-response comparison.
- `data/mujoco_step37b/report.json` — comparison and references to recipe reports.
- `data/mujoco_step37b_tau10ms/` — original effective response.
- `data/mujoco_step37b_tau5ms/` — 5 ms normal response.
- `data/mujoco_step37b_tau2p5ms/` — 2.5 ms normal response.

Each recipe directory includes its actual XML, response recipe, five dense traces,
five canonical traces, independent capsule audits, and a replay-compatible
report. The original topology is referenced from Step 37 instead of copying a
misleading second parameter table into each candidate. Existing outputs are
never overwritten. A failed run may leave completed or partial recipe folders;
preserve them. For a deliberate retry, a fresh `--output-name` can be given to
`contact_response_study.py` directly after examining the cause.

Return `data/mujoco_step37b/report.json` and terminal output. Keep compressed
traces locally unless requested. If execution stops, return
`data/mujoco_step37b_setup.log` and the main `failure.json` when present.

## Optional replay after completion

This uses recorded states only, even for a recipe that did not qualify. It does
not run physics again or save changes. Close each window to advance.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
for response in tau10ms tau5ms tau2p5ms; do
  tools/mujoco_step34/.venv/bin/python \
    tools/mujoco_step36/replay.py \
    --output-name "mujoco_step37b_${response}" \
    --trial passive_1000hz --speed 0.25
done
SH
```

Do not treat a cleaner-looking replay alone as numerical acceptance. A loop
restart is a playback reset, not a discontinuity within the recorded trace.

## Limits

This remains one simplified engineering mannequin. Same-link and joint-attachment
exclusions are inherited; complete mesh equivalence, anatomy, continuous-time
nonpenetration, unbounded passive falls, general balance, new choreography and
multi-person physics are not certified. Two timesteps are a sensitivity check.
Peak contact forces are reported but have no calibrated human-safety threshold.
Passing a 5 mm contact budget is not permission to shift rendered geometry or
use 5 mm as an annotation error tolerance.

The delivered package's tests are standard-library / NumPy artificial-array
checks. Native MuJoCo compilation, stepping, and replay of these new candidates
were not performed in the assistant workspace. The pinned engine could not be
retrieved there. The user's native run supplies that evidence.

## Primary technical references

- MuJoCo 3.14 modeling: https://mujoco.readthedocs.io/en/3.14.0/modeling.html#reference
- Explicit pair friction/reference parameters: https://mujoco.readthedocs.io/en/3.14.0/XMLreference.html#contact-pair
- The fixed design remains `implicitfast` with reference-safety enabled; no new
  integrator, engine version, collision family or contact override is introduced.
