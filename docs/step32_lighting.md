# DanceMotion Step 32 — repeatable ceiling lighting

## Result motivating this step

The operator's single-small-light diagnostic shows clear dancer-shaped floor
shadows. The original four lights all reported shadow casting enabled. This
rules out a scene-wide inability to cast shadows in the tested scene. It does
not uniquely explain the original weak shadows: the diagnostic changed light
count, emitter size, World strength and explicitly selected scene lighting.
The grain in the screenshot has not been diagnosed or certified as resolved.

This step adds reproducible lighting controls and a three-still comparison.
No training, observer evaluation, animation rebuild or perspective-label export.

## One representation and one adapter

`stage.lighting` remains the existing explicit structure: engine, white ceiling
area-light profile, World strength, common radiant power, common emitter size,
and the list of participating ceiling positions. Presets only construct that
data. There are no per-preset rendering branches and no second actor model.

The original `neutral` specification is unchanged. The fixed room, inspector
start and recording-camera rig are still validated against the same fixture.
Lighting validation is now separate: one through four distinct original ceiling
positions, common power 0–10000 W, size 0.05–4 m and World strength 0–1. Lights
remain white, disk-shaped and downward-facing, with normalization and shadows
on. This is deliberately a bounded ceiling-light system, not arbitrary lighting.
Radiant watts in Blender are not the electrical rating of a household bulb.

| Preset | Lights | Size per emitter | Power per emitter | World strength |
|---|---:|---:|---:|---:|
| neutral | Four original ceiling positions | 4 m | 1000 W | 0.08 |
| single_soft | Original position (4, 2.5, 3.8) m | 4 m | 1000 W | 0 |
| single_small | Same single position | 0.25 m | 1000 W | 0 |

Only emitter size differs between the two single-light presets. Normalize=True
keeps total emitter power fixed while size changes. Comparing `neutral` to either
single-light setting also changes total power and World strength; that is not a
single-variable experiment or an equal-brightness comparison.

`stage_scene.apply_lighting` and `verify_lighting` serve both the room builder and
the study. They do not edit body geometry, cameras, materials or animation.
`box_stage.py --lighting ...` makes the settings available to future ordinary
scene generation. `inspection_scene.py` only receives wording updates so its
README and limitations do not incorrectly claim all exports use neutral lighting.

## Install and render only three stills

Save `dancemotion_step32_lighting.py` to `~/Downloads/`.

```bash
bash -euo pipefail <<'SH'
cd ~/Projects/DanceMotion
python3 ~/Downloads/dancemotion_step32_lighting.py --apply
blender --factory-startup --disable-autoexec -b -t 2 --python-exit-code 1 \
  --python src/lighting_study.py -- \
  --report data/box_stage_10_inspection_report.json \
  --camera room_NE --frame 37 --output-name lighting_step32 \
  2>&1 | tee data/lighting_step32.log
SH
```

The study loads the existing verified native room scene. Both the source JSON
and native scene must match their inspection-report hashes. A saved manual
change will stop the study; it will not silently use altered geometry/cameras.
All three images use room_NE, frame 37, 1280x720 pixels and the same color settings.
This is a fixed recording-camera view, not the movable inspector's screenshot.
The preset lighting is applied, the still is rendered, and evaluated mesh and
camera snapshots are checked before and after each render. Render sampling is
128 samples, four shadow rays, eight shadow steps for all three images. The
actual light jitter settings are recorded. These settings are not a promise of
noise-free shadows or physical photometric accuracy.

There is no animation baking or saving of the `.blend`. The original source,
scene and previous reports are never overwritten. The new image and report
folders must be unused. A failed run can leave partial outputs; retain the log
and use a new output name for an intentional retry. No concurrent writers.

Expected progress and completion:

```text
LIGHTING_STUDY_LOAD_VERIFIED_SCENE
LIGHTING_STUDY_RENDER 1/3 neutral frame=37
LIGHTING_STUDY_IMAGE_SAVED neutral 1280x720
...
LIGHTING_STUDY_RENDERED
```

The marker means the images were written and the declared integrity checks
passed. It does not mean image-quality or shadow-quality acceptance.

## Outputs and operator action

```text
renders/lighting_step32/neutral.png
renders/lighting_step32/single_soft.png
renders/lighting_step32/single_small.png
data/lighting_step32/report.json
data/lighting_step32/neutral.json
data/lighting_step32/single_soft.json
data/lighting_step32/single_small.json
```

Each new JSON is a complete canonical source copy differing only in lighting;
these are reproducible scene inputs, not observer targets or a sufficient dataset.
They can later be exported through the ordinary inspection path with fresh names.

```bash
xdg-open renders/lighting_step32/neutral.png
xdg-open renders/lighting_step32/single_soft.png
xdg-open renders/lighting_step32/single_small.png
```

Return the three PNGs, `data/lighting_step32/report.json`, and terminal output.
On failure, return `data/lighting_step32.log`; do not change tolerances to force a pass.
Look for shadow softness and contrast, actor readability, floor contact cues and
remaining speckling. Do not judge physical contact or dynamics from shadows alone.

## Changed files

Guarded backups and replacements: `src/box_stage.py`, `src/stage_scene.py`,
`src/inspection_scene.py` (wording only in the inspection exporter).
Additions: `src/stage_lighting.py`, `src/lighting_study.py`,
`tests/test_stage_lighting.py`, `docs/step32_lighting.md`.
No dependencies, package installation, GPU selection, network or training.
The updater checks captured source hashes, stages tests, preserves old files,
and uses best-effort hash-guarded rollback. It is not a multi-file transaction.

## Evidence boundaries

Pure tests check the original default, finite/range constraints, invalid input,
source invariance across counts/phase modes/presets, changed-camera rejection,
provenance mismatch refusal, output-path constraints and PNG header checks.
The old stage tests are unchanged. No native Blender execution is available in
the assistant workspace for this update; the operator run is the native check.
PNG header/hash checks do not decode or judge lighting. The study checks only
frame 37 by default, not shadow stability during animation. Recorded source
parameters are repeatable; GPU pixels need not be bit-identical across hardware.
The old orthographic exporter continues to reject room scenes. Full perspective
capture, room-aware labels, new choreography, appearance variation, other light
types and model selection remain outside this step.

## Primary references

- Blender 5.0 Light Objects: https://docs.blender.org/manual/en/5.0/render/lights/light_object.html
- Blender 5.0 EEVEE sampling: https://docs.blender.org/manual/en/5.0/render/eevee/render_settings/sampling.html
- Blender 5.0 World API: https://docs.blender.org/api/5.0/bpy.types.World.html
- Blender 5.0 Light API: https://docs.blender.org/api/5.0/bpy.types.Light.html
