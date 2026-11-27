# DanceMotion Step 37 — self-contact qualification

## Objective and evidence boundary

Step 36 held the initial posture, but its floor-only collision model allowed
self-intersection in the passive collapse. The returned 100 Hz arm audit found
its first overlap at 0.44 s, and a minimum capsule gap of -0.1208292623 m at
0.54 s between the right forearm and pelvis sphere. The three powered trials
had no overlap among the original 95 pairs at their recorded canonical samples.
That does not supply missing collision response.

This package changes collision participation, not the dancer's desired pose,
controller, masses, inertias, joint limits, friction, contact solver settings,
torque bounds, or rendering. It adds a candidate self-contact profile and runs
bounded qualification. Native success is not claimed before the local run.

## Collision policy

The accepted 37 actor geometries give 666 unordered pairs. The generated policy
enables 609 and records 57 excluded assembly pairs. All original 95 arm pairs,
and every overlapping pair in the returned audit, are enabled.

Rules, applied from the canonical tree and reference geometry rather than a
failed trajectory:

1. Fixed canonical frames belong to their parent's mechanical rigid link.
   Shapes belonging to the same rigid link do not collide with one another.
2. For two links connected by a mechanical joint, exclude a geometry pair only
   when BOTH geometries occupy that joint's attachment region. Its radius is
   the largest existing capsule radius incident at the canonical joint; when
   no capsule is incident it is zero. A shape occupies the region if its
   distance to the joint anchor is at most that radius. Convex foot-section
   distances use their actual reference hulls, not a whole-foot box.
3. Enable every other pair, including independent arm/core, opposite-arm,
   leg/hand, opposite-leg and opposite-foot shapes.

MuJoCo explicit contact pairs bypass the ordinary parent/child and mask filters.
Every pair explicitly records its contact parameters. Original floor masks and
all mechanical properties remain unchanged. The XML adds the pair table,
contact-profile metadata and a descriptive model name; no geometry is altered.

Important limitation: exclusions apply to whole geom pairs, NOT only the small
joint region. Large relative rotations of excluded attachment pairs are not
certified. Same-rigid-link primitive overlap remains part of the existing model.
This is not a full anatomical, mesh or continuous-time collision guarantee.

## One integration/controller path

The installer replaces only `tools/mujoco_step36/experiment.py` and adds
`tools/mujoco_step36/contact_observations.py`. The existing runner now receives
domain-aware contact observations. The Step 37 orchestration calls that SAME
`run_trial` function and the unchanged controller; it has no new stepping loop.

Floor reactions are external forces. Self-contact forces are internal and MUST
NOT enter the floor-support force, its impulse, or the nonsole-floor criterion.
The shared observer enforces that distinction. A declared geometric monitoring
scope is usable with contacts enabled or disabled, so negative controls cannot
hide an intersection merely by omitting it from the contact list.

Each recorded integration state is checked for native proxy separation among
all declared candidate pairs, using conservative compiled bounding spheres for
pruning. Positive distances are capped at 20 mm; a value at the cap means at
least that separation, not an exact large distance. Negative gaps are retained.
An independent post-run canonical capsule calculation checks all 265 enabled
capsule/sphere pairs and separately the original 95 arm pairs at 100 Hz.

No per-step pose/velocity resets, external support, artificial root force, foot
weld, or gain retuning is introduced. A fall remains an outcome, not a reason
to silently restore the target pose.

## Install and run

Save `DanceMotion-Step37-Self-Contact.zip` in `~/Downloads/`.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion

test ! -L tools
mkdir tools/mujoco_step37
python3 -m zipfile -e \
  "$HOME/Downloads/DanceMotion-Step37-Self-Contact.zip" \
  tools/mujoco_step37

bash tools/mujoco_step37/run.sh \
  2>&1 | tee data/mujoco_step37_setup.log
SH
```

The new tool and output directories must be unused. Existing project sources
are hash-checked, and the replaced runner is backed up under
`data/source_backups/step37-self-contact-<timestamp>/`. Installation uses guarded
per-file publication and best-effort rollback, not one atomic transaction. Do
not edit the project concurrently. Existing tests, controllers, accepted models,
recordings, Blender files and reports are preserved.

The runner uses `tools/mujoco_step34/.venv/bin/python` and MuJoCo 3.14.0. No
package download, install, GPU requirement, Blender execution or training.

Native controls first compare collision detection on neutral and previously
recorded intersecting poses. These are frozen diagnostic states, translated up
to eliminate floor contact. They are NOT physical starting states of the trials.
They also verify that self-contact forces do not become fictitious floor support,
and that conservative distance pruning agrees with unpruned queries.

The actual dynamic trials each start from the previously accepted initial pose:

| Trial | Self-contact | Motors | Simulated duration |
|---|---|---|---:|
| no_selfcontact_1000hz | Off, exact old XML | Off | 0.68 s |
| passive_1000hz | On | Off | 0.68 s |
| passive_2000hz | On | Off | 0.68 s |
| hold_1000hz | On | On | 4 s |
| hold_2000hz | On | On | 4 s |
| tilt_forward_1000hz | On | On, 2-degree initial tilt | 4 s |

The passive window matches the duration of the captured collapse. Those short
trials keep recording through the old height cutoff to compare the same elapsed
window, without resetting the body. Powered holds retain the original fall
cutoff, durations and standing criteria. No long-term fall or balance result is
claimed from the short passive window.

Expected progress:

```text
STEP37_PREFLIGHT_PASS
STEP37_CONTACT_RUNNER_INSTALLED
STEP37_SELF_CONTACT_MODEL_COMPILED
MUJOCO_ACTUATION_MODES_VERIFIED
MUJOCO_ACTUATION_VERIFIED
SELF_CONTACT_NATIVE_CONTROLS_PASS
STEP36_TRIAL ...
STEP37_RECORDED ...
SELF_CONTACT_EXPERIMENT_COMPLETE
BOUNDED_SELF_CONTACT_QUALIFIED
```

`STEP36_TRIAL` messages are expected: the integration runner is reused.
The final outcome can instead be `SELF_CONTACT_NOT_QUALIFIED`. This is a
completed experiment with retained physical failures, not an execution error.
Qualification requires an actual contact reaction, proxy gaps within the
predeclared 5 mm experiment budget, agreement with sampled capsule checks, and
preservation of the previous nominal/tilted hold cases. It does not weaken the
old standing criteria. The 5 mm budget is NOT a production rendering/label
accuracy allowance or a claim of exact hard nonpenetration.

A native setup, provenance or numerical error stops with `STEP37_STOP` and
retains `failure.json` and all partial outputs. Do not replay an incomplete run.
Do not remove old evidence or rerun earlier steps to hide a failure.

## Replay the NEW recorded result

Only after `SELF_CONTACT_EXPERIMENT_COMPLETE`:

```bash
cd ~/Projects/DanceMotion
tools/mujoco_step34/.venv/bin/python tools/mujoco_step36/replay.py \
  --output-name mujoco_step37 --trial passive_1000hz --speed 0.5
```

Then view the powered result:

```bash
tools/mujoco_step34/.venv/bin/python tools/mujoco_step36/replay.py \
  --output-name mujoco_step37 --trial hold_1000hz --speed 0.5
```

The existing viewer is used unchanged. These two trials use the new contact-on
model. Old Step 36 recordings remain unchanged; playing them still shows their
original intersections. The `no_selfcontact_1000hz` control uses the separately
stored baseline model and is not one of the existing viewer's supported labels.
A loop restart is a playback reset, not a discontinuity within the recording.

## Return

Return the terminal output and:

- `data/mujoco_step37/report.json`
- `data/mujoco_step37/collision_policy.json`
- `data/mujoco_step37/contact_probe_report.json`

On execution failure return `data/mujoco_step37_setup.log` and
`data/mujoco_step37/failure.json` when present. Keep dense traces locally unless
requested. Report any remaining visible pass-through even if numerical criteria
pass; do not proceed to new choreography or training on that basis alone.

## Verification performed in the assistant workspace

38 new contract/artificial-array tests passed, as did the 34 unchanged posture
and 27 unchanged actuation-mode tests. Eleven installer tests passed. The final
ZIP was freshly extracted; the included installer was run against a fresh copy
of the accepted project state, and exact backup/payload preservation was checked.

Native MuJoCo is not installed in this workspace; retrieval attempts failed.
Native compilation, contact detection, stepping, contact outcomes and GUI replay
are NOT claimed here. The user's command is the native acceptance step.

## Official references for the engine boundary

- https://mujoco.readthedocs.io/en/3.14.0/computation/index.html#collision-detection
- https://mujoco.readthedocs.io/en/3.14.0/XMLreference.html#contact-pair
- https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html#mj-geomdistance
- https://mujoco.readthedocs.io/en/3.14.0/APIreference/APIfunctions.html#mj-contactforce
